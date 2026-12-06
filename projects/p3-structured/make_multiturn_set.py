"""make_multiturn_set.py —— 从 Glaive 原始数据里抽出「多轮调用」样本。

为什么：我们过去所有的训练/评估都是**单轮单调用**，而 `prep_glaive.py` 当时把多轮样本
过滤掉了（只保留能解析出调用的、并取最后一个调用作为 target）。真实工具调用几乎一定是
多轮，这块能力我们**从没测过**。

做法：
  * 用与 prep_glaive 相同的解析器（含单引号 + 内部 name 防误判）
  * 只保留 **≥2 个 assistant 轮次且每轮都能解析出调用** 的样本
  * 所有 assistant 轮次统一改写成严格 JSON（与单轮训练格式一致）
  * 按 hash 切 train/test

评估兼容性：`eval_glaive.py` 用 `messages[:-1]` 作为输入、最后一条 assistant 作为 gold，
所以多轮样本可以直接用它评估（历史轮次会一起喂给模型）。

用法：
    python make_multiturn_set.py \
        --out-train /workspace/data_v2/mt_train.jsonl \
        --out-test  /workspace/data_v2/mt_test.jsonl \
        --limit 112960
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_glaive import parse_call, segments  # noqa: E402


def to_multiturn(row):
    msgs = [{"role": "system", "content": row.get("system", "")}]
    n_calls = 0
    n_asst = 0
    for role, text in segments(row["chat"]):
        if role == "function response":
            continue
        if role == "user":
            msgs.append({"role": "user", "content": text})
        elif role == "assistant":
            n_asst += 1
            call = parse_call(text)
            if not call:
                # 多轮里只要有一轮不是"纯调用"，就跳过整条（避免混入自然语言目标）
                return None
            msgs.append({"role": "assistant", "content": json.dumps(call, ensure_ascii=False)})
            n_calls += 1
    if n_calls < 2:
        return None
    # 必须以 assistant 结尾（评估时才有 gold）
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if len([m for m in msgs if m["role"] == "assistant"]) < 2:
        return None
    return msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-train", default="/workspace/data_v2/mt_train.jsonl")
    ap.add_argument("--out-test", default="/workspace/data_v2/mt_test.jsonl")
    ap.add_argument("--limit", type=int, default=112960)
    ap.add_argument("--test-pct", type=int, default=15, help="测试集比例（%）")
    args = ap.parse_args()

    from datasets import load_dataset
    raw = load_dataset("glaiveai/glaive-function-calling-v2", split="train")

    train, test = [], []
    scanned = kept = 0
    for i, row in enumerate(raw):
        if i >= args.limit:
            break
        scanned += 1
        msgs = to_multiturn(row)
        if msgs is None:
            continue
        kept += 1
        key = hashlib.sha1(json.dumps(msgs, ensure_ascii=False).encode()).hexdigest()
        bucket = int(key[:8], 16) % 100
        (test if bucket < args.test_pct else train).append({"messages": msgs})

    for path, data in ((args.out_train, train), (args.out_test, test)):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"扫描 {scanned} 条原始样本")
    print(f"多轮样本 {kept} 条（占 {kept/max(scanned,1):.2%}）→ train {len(train)} / test {len(test)}")
    if test:
        ex = test[0]["messages"]
        print(f"\n示例：{len([m for m in ex if m['role']=='assistant'])} 个 assistant 轮次，"
              f"{len([m for m in ex if m['role']=='user'])} 个 user 轮次")
        for m in ex[:6]:
            print(f"  {m['role']:<9} {m['content'][:90]}")


if __name__ == "__main__":
    main()
