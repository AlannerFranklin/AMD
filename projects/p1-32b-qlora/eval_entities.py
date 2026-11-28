"""eval_entities.py —— 实体标注任务的定量评估（micro-F1），支持 BASE / FT 对比。

为什么需要它：GSM8K 上 32B 已经到 96%（接近天花板），微调涨不动。
而这个任务（从 `{{类型:实体}}` 格式的标注数据里学到的能力）**有明确空间**：
base 模型会过度标注、冒号后加空格、带客套前缀 —— 微调后这些都能被纠正。
指标可以量化，且输出短、评估快。

用法：
    # 先做一个"没参与训练"的测试集（换个子集）
    python prep_data.py --dataset m-a-p/COIG-CQIA --config wiki --limit 100 \
        --out /workspace/data/entity_test.jsonl

    # 基线
    python eval_entities.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
        --data /workspace/data/entity_test.jsonl --out /workspace/results/ent_base.jsonl
    # 微调后
    python eval_entities.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
        --adapter /workspace/out/qlora-smoke \
        --data /workspace/data/entity_test.jsonl --out /workspace/results/ent_ft.jsonl

指标：micro-F1（按 (类型, 实体文本) 精确匹配，文本做去空格归一）。
"""
import argparse
import json
import os
import re

import torch

ENT_RE = re.compile(r"\{\{\s*([a-zA-Z_]+)\s*:\s*([^{}]*?)\s*\}\}")


def parse_entities(text):
    """从 {{type:entity}} 里抽出 (type, entity) 集合，归一化空白。"""
    out = set()
    for t, e in ENT_RE.findall(text or ""):
        e = re.sub(r"\s+", "", e)
        if e:
            out.add((t.strip(), e))
    return out


def prf(pred, gold):
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return tp, len(pred), len(gold), p, r, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/models/Qwen2.5-32B-bnb4bit")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="/workspace/data/entity_test.jsonl")
    ap.add_argument("--out", default="/workspace/results/ent.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--four_bit", choices=["1", "0"], default="1")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]
    # 防呆：如果 gold 里根本解析不出 {{type:text}}，说明选错了数据集/子集
    # （例如 COIG-CQIA 的 wiki 子集不是实体标注任务，会得到 0/0 的假结果）
    probe = [parse_entities(r["messages"][1]["content"]) for r in rows[:20]]
    if sum(1 for s in probe if s) == 0:
        raise SystemExit(
            "[fail] 这批数据的 gold 里没有 {{类型:实体}} 格式，评估无意义。\n"
            "       实体标注任务在 COIG-CQIA 的 coig_pc 子集里，例如：\n"
            "       python prep_data.py --dataset m-a-p/COIG-CQIA --config coig_pc --limit 600 --out /workspace/data/coig600.jsonl\n"
            "       tail -n 100 /workspace/data/coig600.jsonl > /workspace/data/entity_test.jsonl"
        )
    print(f"[数据] {len(rows)} 条", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    kw = dict(device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True)
    if args.four_bit == "1":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    else:
        kw["torch_dtype"] = torch.bfloat16

    print("[加载] 底座…", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    if args.adapter:
        from peft import PeftModel
        print(f"[加载] 适配器 {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    TP = P = G = 0
    f1s = []
    with open(args.out, "w", encoding="utf-8") as f, torch.no_grad():
        for i, row in enumerate(rows):
            prompt = row["messages"][0]["content"]
            gold = parse_entities(row["messages"][1]["content"])
            ids = tok(tok.apply_chat_template([{"role": "user", "content": prompt}],
                                              tokenize=False, add_generation_prompt=True),
                      return_tensors="pt").to("cuda")
            out = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            pred = parse_entities(gen)
            tp, np_, ng, p, r, f1 = prf(pred, gold)
            TP += tp; P += np_; G += ng; f1s.append(f1)
            f.write(json.dumps({"i": i, "tp": tp, "n_pred": np_, "n_gold": ng,
                                "p": round(p, 4), "r": round(r, 4), "f1": round(f1, 4),
                                "gen": gen[:1000]}, ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 10 == 0:
                print(f"  {i+1}/{len(rows)}  micro-F1 {(2*TP/(P+G) if P+G else 0):.4f}", flush=True)

    micro_p = TP / P if P else 0.0
    micro_r = TP / G if G else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
    macro_f1 = sum(f1s) / max(len(f1s), 1)

    print("\n=== 结果 ===")
    print(f"模型        {args.model}")
    print(f"适配器      {args.adapter or '(无，基线)'}")
    print(f"样本        {len(rows)}")
    print(f"micro P/R/F1  {micro_p:.4f} / {micro_r:.4f} / {micro_f1:.4f}")
    print(f"macro F1    {macro_f1:.4f}")
    print(f"预测数/金标数 {P} / {G}（预测数远大于金标数 = 过度标注）")
    print(f"明细        {args.out}")
    with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "adapter": args.adapter, "n": len(rows),
                   "micro_p": micro_p, "micro_r": micro_r, "micro_f1": micro_f1,
                   "macro_f1": macro_f1, "n_pred": P, "n_gold": G},
                  f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
