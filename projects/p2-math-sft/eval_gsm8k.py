"""eval_gsm8k.py —— GSM8K 评估：微调前 / 微调后 用同一套脚本、同一条正则。

设计原则（这决定了结论可不可信）：
  1. 同一个脚本评两个模型，**不在两次之间改任何参数**
  2. 答案提取只用一条正则 `#### <数字>`，不用大模型当裁判
  3. 输出逐题明细（jsonl），方便事后按题型/长度切片分析
  4. 先存结果再算分，中途挂了不用重跑

用法：
    # 基线（未微调）
    python eval_gsm8k.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
        --out /workspace/results/gsm8k_base.jsonl
    # 微调后（带 LoRA 适配器）
    python eval_gsm8k.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
        --adapter /workspace/out/math-qlora --out /workspace/results/gsm8k_ft.jsonl
    # 只看趋势
    python eval_gsm8k.py ... --limit 100

耗时参考：32B 4bit 大约 5 秒/题，1319 题 ≈ 1.8 小时。
"""
import argparse
import json
import os
import re
import time

import torch

ANSWER_RE = re.compile(r"####\s*(-?[\d,\.]+)")
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def extract(text: str) -> str:
    """先找 #### 标记；没有就取最后一个数字（GSM8K 的常见兜底）。"""
    m = ANSWER_RE.search(text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = NUM_RE.findall(text)
    return nums[-1].replace(",", "").strip() if nums else ""


def same(a: str, b: str) -> bool:
    if not a or not b:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return a.strip() == b.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/models/Qwen2.5-32B-bnb4bit")
    ap.add_argument("--adapter", default=None, help="LoRA 适配器目录（可选）")
    ap.add_argument("--four_bit", choices=["1", "0"], default="1")
    ap.add_argument("--limit", type=int, default=0, help="0 = 全量 1319 题")
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--out", default="/workspace/results/gsm8k.jsonl")
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    ds = load_dataset("openai/gsm8k", "main", split="test")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"[数据] GSM8K test {len(ds)} 题", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    kwargs = dict(device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True)
    if args.four_bit == "1":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    print("[加载] 底座…", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.adapter:
        from peft import PeftModel
        print(f"[加载] 适配器 {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    print(f"[显存] {torch.cuda.memory_allocated()/2**30:.1f} GiB", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    correct = total = 0
    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as f, torch.no_grad():
        for i, row in enumerate(ds):
            msgs = [{"role": "user",
                     "content": row["question"].strip() + "\n\n先逐步推理，最后一行写 '#### 答案'。"}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").to("cuda")
            out = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, temperature=None, top_p=None,
                                 pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

            pred = extract(gen)
            gold = extract(row["answer"])
            ok = same(pred, gold)
            correct += int(ok)
            total += 1
            f.write(json.dumps({"i": i, "ok": ok, "pred": pred, "gold": gold,
                                "question": row["question"], "gen": gen},
                               ensure_ascii=False) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                acc = correct / total
                eta = (time.time() - t0) / total * (len(ds) - total) / 60
                print(f"  {total}/{len(ds)}  准确率 {acc:.3f}  剩余约 {eta:.0f} 分钟", flush=True)

    acc = correct / max(total, 1)
    print(f"\n=== 结果 ===")
    print(f"模型      {args.model}")
    print(f"适配器    {args.adapter or '(无，基线)'}")
    print(f"题目数    {total}")
    print(f"准确率    {acc:.4f}  ({correct}/{total})")
    print(f"耗时      {(time.time()-t0)/60:.1f} 分钟")
    print(f"明细      {args.out}")
    with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "adapter": args.adapter, "n": total,
                   "correct": correct, "acc": acc,
                   "elapsed_min": round((time.time() - t0) / 60, 1)},
                  f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
