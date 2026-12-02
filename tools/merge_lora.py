"""merge_lora.py —— 把 LoRA adapter 合并进底座，得到一个"完整模型"（用于部署/再量化）。

为什么需要：训练时用 4bit 底座 + LoRA 是最省显存的，但部署时"底座 + adapter"两件套
不方便（尤其要再量化成 AWQ/GPTQ 时，量化工具一般只吃完整模型）。

用法：
    # 方式 A（推荐，省磁盘）：直接从 4bit 底座合并
    python merge_lora.py --base /workspace/models/Qwen2.5-14B-bnb4bit \
        --adapter /workspace/out/glaive-lora-14b \
        --out /workspace/models/Qwen2.5-14B-merged

    # 方式 B（如果 A 失败）：先下 bf16 底座再合并
    python merge_lora.py --base /workspace/models/Qwen2.5-14B-Instruct \
        --adapter /workspace/out/glaive-lora-14b \
        --out /workspace/models/Qwen2.5-14B-merged

内存/磁盘预估（14B）：
    merge 过程峰值内存 ≈ 28–40 GB（要反量化 + 拼权重）
    输出模型 bf16 ≈ 28 GB

注意：
    * 32B 在这台机器（≈50 GB 内存）上**做不了**（需 64 GB+）。
    * 合并后建议先跑一次 100 题评估，确认结果与 adapter 版本一致（±1 pt），再拿去做量化。
"""
import argparse
import gc
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="底座模型目录或 id")
    ap.add_argument("--adapter", required=True, help="LoRA adapter 目录")
    ap.add_argument("--out", required=True, help="合并后模型输出目录")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    print(f"[1/4] 加载底座 {args.base}（CPU，{args.dtype}）", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.base, device_map={"": "cpu"}, torch_dtype=dt, low_cpu_mem_usage=True)
    except Exception as e:
        print(f"[fail] 底座加载失败：{e}", file=sys.stderr)
        print("       如果底座是 bnb-4bit，merge 可能不被支持；请改用 bf16 底座：", file=sys.stderr)
        print("       modelscope download --model Qwen/Qwen2.5-14B-Instruct "
              "--local_dir /workspace/models/Qwen2.5-14B-Instruct", file=sys.stderr)
        sys.exit(1)

    print(f"[2/4] 挂载 adapter {args.adapter}", flush=True)
    model = PeftModel.from_pretrained(model, args.adapter)

    print("[3/4] 合并（merge_and_unload）… 这一步最吃内存", flush=True)
    model = model.merge_and_unload(safe_merge=True)
    model = model.to(dt)
    gc.collect()

    print(f"[4/4] 保存到 {args.out}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True, max_shard_size="5GB")
    try:
        tok = AutoTokenizer.from_pretrained(args.adapter)
    except Exception:
        tok = AutoTokenizer.from_pretrained(args.base)
    tok.save_pretrained(args.out)

    size = sum(os.path.getsize(os.path.join(args.out, f))
               for f in os.listdir(args.out) if os.path.isfile(os.path.join(args.out, f)))
    print(f"[OK] 合并完成：{args.out}（约 {size/1024**3:.1f} GB）")
    print("     下一步验证：用同一个 eval_glaive.py 评估它（不传 --adapter），应与 adapter 版本一致")


if __name__ == "__main__":
    main()
