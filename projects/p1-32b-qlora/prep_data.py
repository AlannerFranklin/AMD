"""prep_data.py —— 把公开指令数据集整理成 train_qlora.py 能吃的 jsonl。

不依赖任何"自己造"的数据：只做格式转换。

用法（实例里）：
    python prep_data.py --dataset m-a-p/COIG-CQIA --split train --limit 5000
    python prep_data.py --local /workspace/data/coig.json --out /workspace/data/sft.jsonl

输出每行一个 {"messages": [{"role": ..., "content": ...}]}。

字段映射是启发式的，覆盖常见的几种公开集格式：
  messages / conversations / instruction+input+output / question+answer / prompt+response
转换后务必 `head -3 sft.jsonl` 人工看一眼，别把空数据喂进训练。
"""
import argparse
import json
import os


def to_messages(row):
    # 1) 已经是 OpenAI messages 格式
    if isinstance(row.get("messages"), list) and row["messages"]:
        return [{"role": m.get("role", "user"), "content": m.get("content", "")} for m in row["messages"]]

    # 2) ShareGPT 风格：conversations
    if isinstance(row.get("conversations"), list) and row["conversations"]:
        out = []
        for m in row["conversations"]:
            role = "user" if m.get("from") in ("human", "user") else "assistant"
            out.append({"role": role, "content": m.get("value") or m.get("content") or ""})
        return out

    # 3) Alpaca 风格：instruction / input / output
    if row.get("instruction"):
        user = str(row["instruction"])
        if row.get("input"):
            user += "\n\n" + str(row["input"])
        return [{"role": "user", "content": user}, {"role": "assistant", "content": str(row.get("output", ""))}]

    # 4) 问答风格
    if row.get("question") and row.get("answer"):
        return [{"role": "user", "content": str(row["question"])},
                {"role": "assistant", "content": str(row["answer"])}]

    # 5) prompt / response
    if row.get("prompt") and row.get("response"):
        return [{"role": "user", "content": str(row["prompt"])},
                {"role": "assistant", "content": str(row["response"])}]

    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="m-a-p/COIG-CQIA", help="HuggingFace / ModelScope 数据集 id")
    ap.add_argument("--config", default=None,
                    help="数据集的子配置。COIG-CQIA 必须给：coig_pc / wiki / zhihu / finance / "
                         "segmentfault / douban / exam / logi_qa / xhs / wikihow / ruozhiba / "
                         "human_value / chinese_traditional")
    ap.add_argument("--local", help="本地文件（json/jsonl/parquet），给了就不下载")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=5000, help="最多取多少条（先小规模跑通）")
    ap.add_argument("--out", default="/workspace/data/sft.jsonl")
    ap.add_argument("--min-chars", type=int, default=40, help="丢掉太短的样本")
    args = ap.parse_args()

    if args.local:
        with open(args.local, encoding="utf-8") as f:
            raw = [json.loads(line) for line in f if line.strip()] if args.local.endswith(".jsonl") \
                else json.load(f)
        if isinstance(raw, dict):
            raw = raw.get("data") or raw.get("rows") or []
    else:
        from datasets import load_dataset
        # COIG-CQIA 这类"多子集"数据集必须显式给 config，否则 datasets 直接报
        # ValueError: Config name is missing.
        ds = load_dataset(args.dataset, args.config, split=args.split) if args.config \
            else load_dataset(args.dataset, split=args.split)
        raw = list(ds)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    kept = dropped = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for row in raw:
            if kept >= args.limit:
                break
            msgs = to_messages(row if isinstance(row, dict) else {})
            if not msgs or len(msgs) < 2:
                dropped += 1
                continue
            total = sum(len(m["content"]) for m in msgs)
            if total < args.min_chars or not msgs[-1]["content"].strip():
                dropped += 1
                continue
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
            kept += 1

    print(f"写入 {args.out}：保留 {kept} 条，丢弃 {dropped} 条")
    print("下一步务必抽查：")
    print(f"    head -2 {args.out}")


if __name__ == "__main__":
    main()
