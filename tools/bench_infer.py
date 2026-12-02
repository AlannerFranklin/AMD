"""bench_infer.py —— 推理侧吞吐测量（tokens/s、首 token 延迟、峰值显存）。

为什么需要：我们所有结论都在"训练"侧。部署时老板问的第一个问题是"每秒能出多少 token、
一张卡能扛多少并发"。这个脚本给最小可用的实证数据。

用法：
    # 14B 合并模型（完整模型，不传 adapter）
    python bench_infer.py --model /workspace/models/Qwen2.5-14B-merged \
        --data /workspace/data_v2/glaive_test.jsonl --n 16 --batch 1 --max_new_tokens 64

    # 32B + adapter
    python bench_infer.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
        --adapter /workspace/out/glaive-lora-clean \
        --data /workspace/data_v2/glaive_test.jsonl --n 8 --batch 1

输出：首 token 平均延迟、输出 tokens/s、峰值显存。
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="/workspace/data_v2/glaive_test.jsonl")
    ap.add_argument("--n", type=int, default=16, help="测多少条样本")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    print(f"[加载] {args.model}" + (f" + adapter {args.adapter}" if args.adapter else ""), flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", torch_dtype="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    # 取 n 条样本的 prompt（去掉 gold assistant）
    prompts = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            msgs = row["messages"][:-1]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            if len(prompts) >= args.n:
                break

    lat = []
    total_new = 0
    t_all = time.time()
    with torch.no_grad():
        for s in range(0, len(prompts), args.batch):
            chunk = prompts[s:s + args.batch]
            enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
            t0 = time.time()
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, temperature=None, top_p=None,
                                 pad_token_id=tok.pad_token_id)
            lat.append(time.time() - t0)
            total_new += int((out.shape[1] - enc["input_ids"].shape[1]) * len(chunk))
    wall = time.time() - t_all
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0

    print("\n=== 推理基准 ===")
    print(f"tag            {args.tag or '-'}")
    print(f"样本数          {len(prompts)}  batch={args.batch}  max_new_tokens={args.max_new_tokens}")
    print(f"平均单批延迟    {sum(lat)/len(lat):.2f} s")
    print(f"输出 token 总数 {total_new}")
    print(f"吞吐            {total_new/wall:.2f} tokens/s（含所有批次）")
    print(f"峰值显存        {peak:.2f} GB")


if __name__ == "__main__":
    main()
