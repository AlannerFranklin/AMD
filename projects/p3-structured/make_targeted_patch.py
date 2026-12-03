"""make_targeted_patch.py —— 针对错误分析结果做"定向过采样"。

原理：不改样本内容，只提高高频失败函数的出现权重（重复 N 次）。
好处是零风险（不会引入伪造数据），且完全可解释："对 6 个最常错的函数过采样 3 倍"。

用法：
    # 从错误分析结果自动取高频失败函数
    python make_targeted_patch.py \
        --train /workspace/data_v2/glaive_train.jsonl \
        --analysis /workspace/results/error_analysis.json \
        --top 6 --factor 3 \
        --out /workspace/data_v2/glaive_train_patch.jsonl

    # 或手动指定函数
    python make_targeted_patch.py --train ... --functions generate_qr_code search_books --factor 3 --out ...
"""
import argparse
import json
import os
from collections import Counter


def gold_fn(row):
    try:
        return json.loads(row["messages"][-1]["content"]).get("name")
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--analysis", default=None, help="error_analysis.json，用其中的 top_functions")
    ap.add_argument("--top", type=int, default=6, help="取前 N 个失败函数")
    ap.add_argument("--functions", nargs="*", default=None, help="手动指定函数名")
    ap.add_argument("--factor", type=int, default=3, help="过采样倍数")
    ap.add_argument("--max-dup", type=int, default=8, help="单个样本最多重复次数，防止极端重复")
    args = ap.parse_args()

    funcs = args.functions
    if not funcs:
        if not args.analysis or not os.path.isfile(args.analysis):
            raise SystemExit("需要 --functions 或 --analysis")
        a = json.load(open(args.analysis, encoding="utf-8"))
        funcs = list(a.get("top_functions", {}).keys())[:args.top]
    print(f"过采样目标函数（{args.factor}×）：{funcs}")

    rows = []
    with open(args.train, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(line if line.endswith("\n") else line + "\n")

    kept, dup = 0, 0
    cnt_before = Counter()
    for line in rows:
        cnt_before[gold_fn(json.loads(line))] += 1

    with open(args.out, "w", encoding="utf-8") as g:
        for line in rows:
            fn = gold_fn(json.loads(line))
            times = args.factor if fn in funcs else 1
            times = min(times, args.max_dup)
            for _ in range(times):
                g.write(line)
            kept += 1
            dup += times - 1

    n_out = sum(1 for _ in open(args.out, encoding="utf-8"))
    print(f"原 {len(rows)} 条 → 新 {n_out} 条（新增重复 {dup} 条）")
    print("被过采样的函数在训练集中的原始条数：")
    for fn in funcs:
        print(f"  {fn:<28} {cnt_before.get(fn, 0)}")

    # 训练步数估算（有效 batch 8）
    print(f"\n预计训练步数（有效 batch 8）：{n_out // 8}")


if __name__ == "__main__":
    main()
