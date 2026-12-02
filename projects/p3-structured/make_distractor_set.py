"""make_distractor_set.py —— 给测试集加"干扰函数"，用来测「从多个候选里选对」的能力。

背景：Glaive 里约 70% 的样本 system 只给了 1 个函数，等于从没测过"函数选择"。
真实场景通常有几十个候选，选错就全错。这个脚本把每条测试样本的 system 扩展成
k 个候选（保留原本的那个 + 从全集里抽 k-1 个干扰项），其余字段不动。

用法：
    python make_distractor_set.py \
        --train /workspace/data_v2/glaive_train.jsonl \
        --test  /workspace/data_v2/glaive_test.jsonl \
        --outdir /workspace/data_v2 --k 2 3

产出：
    glaive_test_k2.jsonl / glaive_test_k3.jsonl
"""
import argparse
import json
import os
import random
import re

HEAD = "SYSTEM: You are a helpful assistant with access to the following functions. Use them if required - "


def extract_tool(system_text):
    """从 system 文本里抽出那个函数定义 JSON，返回 (前缀, 对象, 规范化字符串)。"""
    i = system_text.find("{")
    j = system_text.rfind("}")
    if i == -1 or j == -1 or j <= i:
        return None
    raw = system_text[i:j + 1]
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return system_text[:i], obj, json.dumps(obj, ensure_ascii=False, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/workspace/data_v2/glaive_train.jsonl")
    ap.add_argument("--test", default="/workspace/data_v2/glaive_test.jsonl")
    ap.add_argument("--outdir", default="/workspace/data_v2")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # 1) 建干扰项池：从训练集+测试集收集所有不同的函数定义
    pool = {}
    for path in (args.train, args.test):
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                sysmsg = next((m["content"] for m in row["messages"] if m["role"] == "system"), "")
                got = extract_tool(sysmsg)
                if got:
                    _, obj, key = got
                    pool.setdefault(key, obj)
    print(f"干扰项池：{len(pool)} 个不同的函数定义")
    keys = list(pool.keys())

    # 2) 逐条构造 k 候选版本
    with open(args.test, encoding="utf-8") as f:
        tests = [json.loads(line) for line in f if line.strip()]

    # 先写 k=1 基线文件：与 k=2/3 严格同一批样本（内容不变），否则三组不可比
    k1_path = os.path.join(args.outdir, "glaive_test_k1.jsonl")
    kept = []
    with open(args.test, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            sysmsg = next((m["content"] for m in row["messages"] if m["role"] == "system"), "")
            if extract_tool(sysmsg):
                kept.append(row)
    with open(k1_path, "w", encoding="utf-8") as g:
        for row in kept:
            g.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"k=1 baseline (extendable subset): {len(kept)} rows -> {k1_path}")

    for k in args.k:
        out = os.path.join(args.outdir, f"glaive_test_k{k}.jsonl")
        made = skipped = 0
        with open(out, "w", encoding="utf-8") as g:
            for row in tests:
                msgs = [dict(m) for m in row["messages"]]
                si = next((i for i, m in enumerate(msgs) if m["role"] == "system"), None)
                if si is None:
                    skipped += 1
                    continue
                got = extract_tool(msgs[si]["content"])
                if not got:
                    skipped += 1
                    continue
                prefix, own, own_key = got
                # 抽 k-1 个与自身不同的干扰项
                cand = [x for x in keys if x != own_key]
                if len(cand) < k - 1:
                    skipped += 1
                    continue
                picks = rng.sample(cand, k - 1)
                parts = [json.dumps(own, ensure_ascii=False)] + \
                        [json.dumps(pool[p], ensure_ascii=False) for p in picks]
                new_sys = (prefix or HEAD) + " ".join(parts)
                msgs[si]["content"] = new_sys
                g.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
                made += 1
        print(f"k={k}: 生成 {made} 条（跳过 {skipped} 条）-> {out}")


if __name__ == "__main__":
    main()
