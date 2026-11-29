"""make_hard_subset.py —— 从 Glaive 数据里切出"难子集"，用来暴露 93% 里的水分。

为什么需要：我们在"单函数、1-2 个参数"的样本上做到 93.05%，
但真实场景的失败往往集中在：参数多的调用（要正确填 4-6 个字段）、
函数候选多的场景（要从一堆函数里选对）。

用法：
    python make_hard_subset.py \
        --train /workspace/data/glaive_train.jsonl \
        --test  /workspace/data/glaive_test.jsonl \
        --outdir /workspace/data --min-args 3

产出：
    galive_test_hard.jsonl / galive_train_hard.jsonl   参数数 ≥ min_args
    并打印长度/参数数分布，方便判断"难子集还剩多少题"
"""
import argparse
import json
import os
from collections import Counter


def args_count(row):
    try:
        target = json.loads(row["messages"][-1]["content"])
        a = target.get("arguments", {})
        return len(a) if isinstance(a, dict) else 0
    except Exception:
        return 0


def count_functions_in_system(row):
    """看 system 里给了几个函数定义（粗估：数 '"name"' 出现次数）。"""
    for m in row["messages"]:
        if m["role"] == "system":
            return m["content"].count('"name"')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="/workspace/data/glaive_train.jsonl")
    ap.add_argument("--test", default="/workspace/data/glaive_test.jsonl")
    ap.add_argument("--outdir", default="/workspace/data")
    ap.add_argument("--min-args", type=int, default=3)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    for tag, src in (("train", args.train), ("test", args.test)):
        rows = []
        with open(src, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        n = len(rows)
        dist = Counter(min(args_count(r), 8) for r in rows)
        fn_dist = Counter(count_functions_in_system(r) for r in rows)

        # 难子集：参数 ≥ min_args
        hard = [r for r in rows if args_count(r) >= args.min_args]
        out = os.path.join(args.outdir, f"glaive_{tag}_hard.jsonl")
        with open(out, "w", encoding="utf-8") as f:
            for r in hard:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(f"\n=== {tag} ===")
        print(f"总样本 {n}")
        print(f"参数个数分布（≥8 归到 8）：{dict(sorted(dist.items()))}")
        print(f"system 里的函数个数分布：{dict(sorted(fn_dist.items()))}")
        print(f"参数 ≥ {args.min_args} 的样本：{len(hard)} ({len(hard)/max(n,1):.1%}) -> {out}")
        if len(hard) == 0:
            print(f"[warn] 难子集为空，试试 --min-args 2")

    # 额外：给出一个"多函数候选"的视角（如果 system 里函数数 ≥2）
    print("\n提示：如果 system 里的函数数普遍是 1，那么「选错函数」这类失败在 Glaive 里本身就测不到；")
    print("      要测它需要 BFCL 那类多函数候选的数据集。")


if __name__ == "__main__":
    main()
