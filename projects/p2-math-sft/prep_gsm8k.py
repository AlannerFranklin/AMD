"""prep_gsm8k.py —— 准备数学微调数据（GSM8K 风格，带推理过程 + #### 答案）。

为什么选数学：评估最干净（答案可精确匹配），几百条就能出结论，
适合把"微调→评估"这条闭环先跑通。代码生成（HumanEval）成本更高，放到后面。

数据来源（公开）：
  - gsm8k（openai/gsm8k, config=main, split=train）：约 7.5k 条，答案里有 "#### 数字"
  - 或 MetaMathQA（meta-math/MetaMathQA）：规模更大，含多种改写

用法：
    python prep_gsm8k.py --out /workspace/data/math_sft.jsonl --limit 5000
    python prep_gsm8k.py --dataset meta-math/MetaMathQA --out /workspace/data/math_sft.jsonl

输出：每行 {"messages":[{user...},{assistant...}]}，assistant 里保留 "#### 数字" 结尾，
方便评估脚本用同一个正则提取答案。
"""
import argparse
import json
import os
import re

ANSWER_RE = re.compile(r"####\s*(-?[\d,\.]+)")


def clean_num(s: str) -> str:
    return s.replace(",", "").replace("$", "").strip()


def from_gsm8k(row):
    q = row.get("question") or ""
    a = row.get("answer") or ""
    m = ANSWER_RE.search(a)
    if not q or not m:
        return None
    # 保留完整推理过程（assistant 要学着写推理），只规范化答案标记
    return {"messages": [
        {"role": "user", "content": q.strip()},
        {"role": "assistant", "content": a.strip()},
    ]}


def from_metamath(row):
    q = row.get("query") or ""
    a = row.get("response") or ""
    m = ANSWER_RE.search(a)
    if not q or not m:
        return None
    return {"messages": [
        {"role": "user", "content": q.strip()},
        {"role": "assistant", "content": a.strip()},
    ]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="openai/gsm8k")
    ap.add_argument("--config", default="main", help="gsm8k 需要 main；MetaMathQA 传空字符串")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=5000)
    ap.add_argument("--out", default="/workspace/data/math_sft.jsonl")
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset(args.dataset, args.config or None, split=args.split) if args.config \
        else load_dataset(args.dataset, split=args.split)

    conv = from_gsm8k if "gsm8k" in args.dataset.lower() else from_metamath
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    kept = dropped = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for row in ds:
            if kept >= args.limit:
                break
            item = conv(row)
            if not item:
                dropped += 1
                continue
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            kept += 1

    print(f"写入 {args.out}：{kept} 条（丢弃 {dropped}）")
    print("抽查：head -1 " + args.out + " | python -m json.tool")


if __name__ == "__main__":
    main()
