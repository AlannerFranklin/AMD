"""prep_glaive.py —— 从 Glaive Function Calling v2 抽"单轮函数调用"样本。

设计要点（为什么这样抽）：
  1. **只取第一轮就是 function call 的样本**：多轮里含 FUNCTION RESPONSE，输入输出不干净，
     而且评估时要模拟环境返回值，复杂且易错。
  2. **把目标统一成纯 JSON**：`{"name": ..., "arguments": {...}}`。
     原始格式是 `<functioncall> {"name": ..., "arguments": "<JSON 字符串>"}`，
     嵌套字符串会让评估变复杂；统一成 dict 后可以直接做字典精确匹配。
  3. **system（可用函数定义）放进 messages**，保持任务真实。
  4. **按 hash 切分 train/test**，保证两者不重叠、可复现。

注：解析 JSON 用的是**括号配对扫描**，不是正则 `\\{.*?\\}`。
正则遇到嵌套结构（`{"name":x,"arguments":{...}}`）只会匹配到内层第一个 `}`，
会把 90% 的样本误判为"解析失败"而丢弃 —— 这是第一版的真实 bug（5000 条只剩 54 条）。

用法：
    python prep_glaive.py --limit 5000 --out-train /workspace/data/glaive_train.jsonl \
        --out-test /workspace/data/glaive_test.jsonl --test-ratio 0.1
"""
import argparse
import hashlib
import json
import os
import re

ASSISTANT_RE = re.compile(r"ASSISTANT:\s*(.*?)(?=USER:|FUNCTION RESPONSE:|$)", re.S)
USER_RE = re.compile(r"USER:\s*(.*?)(?=ASSISTANT:|$)", re.S)
FC_TAG = "<functioncall>"


def find_json_object(s, start=0):
    """从 s[start:] 里找第一个完整的 JSON 对象（括号配对 + 字符串转义处理）。"""
    i = s.find("{", start)
    while i != -1:
        depth = 0
        in_str = False
        esc = False
        for j in range(i, len(s)):
            c = s[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        chunk = s[i:j + 1]
                        try:
                            return json.loads(chunk)
                        except json.JSONDecodeError:
                            break          # 这一段不合法，往后找下一个 '{'
        i = s.find("{", i + 1)
    return None


def first_turn_is_call(chat):
    """返回 (user_text, target_dict) 或 None。

    只接受：第一个 USER 之后紧跟第一个 ASSISTANT，且该 ASSISTANT 含 function call。
    """
    u = USER_RE.search(chat)
    if not u:
        return None
    user_text = u.group(1).strip()
    if not user_text:
        return None

    a = ASSISTANT_RE.search(chat, u.end())
    if not a:
        return None
    a_text = a.group(1).strip()

    pos = a_text.find(FC_TAG)
    if pos == -1:
        return None

    # 用真正的 JSON 解析器逐个尝试，挑"看起来像函数调用"的那个对象。
    # 判据：有 name、name 不含空格（'John Doe' 这种是内层 arguments，不是函数名）。
    # 这一步是必须的：手写括号扫描在双重转义（\\"）上会判错并回退到内层对象。
    raw = None
    dec = json.JSONDecoder()
    idx = a_text.find("{", pos)
    while idx != -1:
        try:
            obj, _end = dec.raw_decode(a_text[idx:])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            nm = obj.get("name")
            if isinstance(nm, str) and nm.strip() and " " not in nm.strip():
                raw = obj
                break
        idx = a_text.find("{", idx + 1)
    if raw is None:
        return None

    name = raw.get("name")
    args = raw.get("arguments")
    if not name:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None

    return user_text, {"name": name, "arguments": args}


def h_split(key, ratio):
    """稳定切分：同一 key 永远落到同一边。"""
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="glaiveai/glaive-function-calling-v2")
    ap.add_argument("--limit", type=int, default=5000, help="最多处理多少原始样本")
    ap.add_argument("--test-ratio", type=float, default=0.1)
    ap.add_argument("--out-train", default="/workspace/data/glaive_train.jsonl")
    ap.add_argument("--out-test", default="/workspace/data/glaive_test.jsonl")
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset(args.dataset, split="train")
    n = min(args.limit, len(ds)) if args.limit else len(ds)
    print(f"原始 {len(ds)} 条，处理前 {n} 条", flush=True)

    for path in (args.out_train, args.out_test):
        os.makedirs(os.path.dirname(path), exist_ok=True)

    seen = set()
    kept = dropped = tr = te = 0
    ftrain = open(args.out_train, "w", encoding="utf-8")
    ftest = open(args.out_test, "w", encoding="utf-8")
    try:
        for i in range(n):
            row = ds[i]
            got = first_turn_is_call(row.get("chat", ""))
            if not got:
                dropped += 1
                continue
            user_text, target = got
            key = user_text[:200] + "|" + target["name"]
            if key in seen:
                dropped += 1
                continue
            seen.add(key)

            msgs = []
            sys_msg = (row.get("system") or "").strip()
            if sys_msg:
                msgs.append({"role": "system", "content": sys_msg})
            msgs.append({"role": "user", "content": user_text})
            msgs.append({"role": "assistant",
                         "content": json.dumps(target, ensure_ascii=False)})
            rec = json.dumps({"messages": msgs}, ensure_ascii=False) + "\n"

            if h_split(key, args.test_ratio):
                ftest.write(rec)
                te += 1
            else:
                ftrain.write(rec)
                tr += 1
            kept += 1
            if kept % 500 == 0:
                print(f"  已保留 {kept}（丢弃 {dropped}）train {tr} / test {te}", flush=True)
    finally:
        ftrain.close()
        ftest.close()

    rate = kept / n if n else 0
    print(f"\n完成：保留 {kept} 条（丢弃 {dropped}），保留率 {rate:.1%}")
    print(f"  train {tr} -> {args.out_train}")
    print(f"  test  {te} -> {args.out_test}")
    if tr < 300:
        print("\n[warn] 训练集不足 300 条，先加大 --limit（比如 20000）再训练。")
    print("\n下一步（必须）：审计训练集")
    print(f"  python tools/audit_dataset.py --data {args.out_train} --show 2")


if __name__ == "__main__":
    main()
