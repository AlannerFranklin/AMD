"""audit_dataset.py —— 训练前必须跑的数据审计。

为什么需要它：2026-11-28 那次训练用 COIG-CQIA `coig_pc` 的 500 条做 SFT，
训完发现整个子集 2842 条里**只有 16 条是实体标注任务**，而且全在前 500 行（全被训练过）。
教训：**没做数据审计就训练，评估指标无从解释，结论只能降级。**

用法：
    python tools/audit_dataset.py --data /workspace/data/sft.jsonl
    python tools/audit_dataset.py --data /workspace/data/coig5000.jsonl --show 3
"""
import argparse
import hashlib
import json
import re
import statistics
from collections import Counter

# 常见输出形态的粗分类（用于看数据是否"混合任务"）
FORMATS = [
    ("花括号实体标注 {{type:text}}", re.compile(r"\{\{\s*[a-zA-Z_]+\s*:")),
    ("POS/词性标注 (Xxx)", re.compile(r"\([A-Z][A-Za-z]{1,6}\)")),
    ("JSON 对象", re.compile(r'^\s*[\{\[]')),
    ("代码块 ```", re.compile(r"```")),
    ("函数调用 function_call/call", re.compile(r"function_call|\"arguments\"")),
    ("公式 LaTeX", re.compile(r"\\\(|\\\[|\$[^$]{2,}\$")),
]


def classify(text):
    tags = [name for name, rx in FORMATS if rx.search(text)]
    return tags or ["纯自然语言"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--show", type=int, default=0, help="额外打印前 N 条样本摘要")
    ap.add_argument("--max_chars_show", type=int, default=160)
    args = ap.parse_args()

    rows = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    n = len(rows)
    if n == 0:
        raise SystemExit("数据为空")

    print(f"=== 基本信息 ===")
    print(f"样本数        {n}")

    # ---- 结构 ----
    roles_bad = sum(1 for r in rows if len(r.get("messages", [])) < 2)
    print(f"消息不足 2 条 {roles_bad}")

    # ---- 长度 ----
    def assistant_text(r):
        msgs = r.get("messages", [])
        return msgs[-1].get("content", "") if msgs else ""

    user_lens = [len(r["messages"][0].get("content", "")) for r in rows if r.get("messages")]
    ans_lens = [len(assistant_text(r)) for r in rows]
    print(f"\n=== 长度分布（字符）===")
    for name, arr in (("user", user_lens), ("assistant", ans_lens)):
        arr_sorted = sorted(arr)
        print(f"{name:10s} 中位数 {statistics.median(arr):6.0f}  均值 {statistics.mean(arr):6.0f}"
              f"  P90 {arr_sorted[int(len(arr_sorted)*0.9)]:6d}  最长 {max(arr):6d}")

    # ---- 任务形态分布（关键）----
    print(f"\n=== assistant 输出形态分布（看是否混合任务）===")
    counter = Counter()
    for r in rows:
        for t in classify(assistant_text(r)):
            counter[t] += 1
    for tag, c in counter.most_common():
        print(f"{tag:28s} {c:5d}  ({c/n:.1%})")

    # ---- 重复 ----
    hashes = set()
    dup = 0
    for r in rows:
        h = hashlib.md5((json.dumps(r["messages"], ensure_ascii=False)).encode()).hexdigest()
        if h in hashes:
            dup += 1
        hashes.add(h)
    print(f"\n=== 重复 ===")
    print(f"完全重复样本  {dup}  ({dup/n:.1%})")

    # ---- 样本 ----
    if args.show:
        print(f"\n=== 前 {args.show} 条摘要 ===")
        for i, r in enumerate(rows[: args.show]):
            q = r["messages"][0].get("content", "")[: args.max_chars_show].replace("\n", " ")
            a = assistant_text(r)[: args.max_chars_show].replace("\n", " ")
            print(f"[{i}] U: {q}")
            print(f"     A: {a}\n")

    # ---- 判定 ----
    print("=== 判定 ===")
    top_tag, top_c = counter.most_common(1)[0]
    ratio = top_c / n
    if ratio < 0.6:
        print(f"[警告] 最大一类只占 {ratio:.0%}（{top_tag}）——**这是一个混合任务集**。")
        print("       直接用它做 SFT，训完无法解释「学到了什么」；评估也会失去意义。")
        print("       建议：先按形态过滤出单一任务，再训。")
    else:
        print(f"[OK] 主任务占比 {ratio:.0%}（{top_tag}），形态相对统一。")
    if dup / n > 0.05:
        print(f"[警告] 重复率 {dup/n:.0%} 偏高，训练时容易过拟合重复样本。")


if __name__ == "__main__":
    main()
