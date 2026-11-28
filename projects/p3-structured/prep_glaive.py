"""prep_glaive.py —— 从 Glaive Function Calling v2 抽"函数调用"样本。

设计要点：
  1. **允许多轮**：把"第一次函数调用之前的对话"整段作为输入（USER 轮 + 前面的 ASSISTANT 文字回复），
     目标仍是那次调用的纯 JSON。第一版只取"第一轮就是调用"的样本，保留率只有 0.7%
     —— 因为 Glaive 里大量样本先寒暄/拒绝，到第二轮才调用。
  2. **目标统一成纯 JSON** `{"name": ..., "arguments": {...}}`：丢掉 `<functioncall>` 包装和
     arguments 的嵌套字符串，评估才能做严格字典相等。
  3. **system（可用函数定义）保留**，任务才真实。
  4. **按 hash 切分 train/test**，不重叠、可复现。

用法：
    python prep_glaive.py --limit 20000 \
        --out-train /workspace/data/glaive_train.jsonl \
        --out-test  /workspace/data/glaive_test.jsonl --test-ratio 0.1
"""
import argparse
import hashlib
import json
import os
import re

# 按 USER / ASSISTANT / FUNCTION RESPONSE 三个标记切段
SEG_RE = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE)\s*:\s*", re.S)
FC_TAG = "<functioncall>"


def parse_call(text):
    """从一段 ASSISTANT 文本里解析出 {"name":..., "arguments":{...}}。

    用 json.raw_decode 逐个候选对象尝试，并要求 name 不含空格
    （内层 arguments 里的 {"name": "John Doe"} 会被这条规则排除）。
    """
    pos = text.find(FC_TAG)
    if pos == -1:
        return None
    dec = json.JSONDecoder()
    idx = text.find("{", pos)
    while idx != -1:
        try:
            obj, _ = dec.raw_decode(text[idx:])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            nm = obj.get("name")
            if isinstance(nm, str) and nm.strip() and " " not in nm.strip():
                args = obj.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        return None
                if args is None:
                    args = {}
                if not isinstance(args, dict):
                    return None
                return {"name": nm.strip(), "arguments": args}
        idx = text.find("{", idx + 1)
    return None


def segments(chat):
    """把 chat 切成 [(role, text), ...]。"""
    parts = SEG_RE.split(chat)
    out = []
    i = 1
    while i + 1 < len(parts):
        out.append((parts[i].lower(), parts[i + 1].strip()))
        i += 2
    return out


def to_sample(row):
    """返回 (messages, target) 或 None。允许调用发生在前几轮之后。"""
    segs = segments(row.get("chat", ""))
    messages = []
    for role, text in segs:
        if not text:
            continue
        if role == "function response":
            break                      # 首次调用之后的环境返回，不要
        if role == "user":
            messages.append({"role": "user", "content": text})
        elif role == "assistant":
            target = parse_call(text)
            if target is not None:
                if not any(m["role"] == "user" for m in messages):
                    return None
                messages.append({"role": "assistant",
                                 "content": json.dumps(target, ensure_ascii=False)})
                sys_msg = (row.get("system") or "").strip()
                if sys_msg:
                    messages.insert(0, {"role": "system", "content": sys_msg})
                return messages, target
            # 不是调用的 assistant 回复：作为上下文保留
            if len(text) <= 800:
                messages.append({"role": "assistant", "content": text})
    return None


def h_split(key, ratio):
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < ratio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="glaiveai/glaive-function-calling-v2")
    ap.add_argument("--limit", type=int, default=20000, help="最多处理多少原始样本（全量约 113000）")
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
            got = to_sample(row)
            if not got:
                dropped += 1
                continue
            messages, target = got
            key = json.dumps(messages[:-1], ensure_ascii=False, sort_keys=True)
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            rec = json.dumps({"messages": messages}, ensure_ascii=False) + "\n"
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

    print(f"\n完成：保留 {kept} 条（丢弃 {dropped}），保留率 {kept/max(n,1):.1%}")
    print(f"  train {tr} -> {args.out_train}")
    print(f"  test  {te} -> {args.out_test}")
    if tr < 300:
        print("\n[warn] 训练集不足 300 条，加大 --limit 再来。")
    print("\n下一步（必须）：审计训练集")
    print(f"  python tools/audit_dataset.py --data {args.out_train} --show 3")


if __name__ == "__main__":
    main()
