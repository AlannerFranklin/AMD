"""train_unsloth.py —— 用 Unsloth 自己的加载器做 32B QLoRA。

为什么需要它：在 Base 镜像里用 transformers 的 from_pretrained 加载 4bit 预量化 32B，
实测卡在 `Params4bit.to("cuda")`（CPU 加载只要 3 秒，搬到 GPU 就挂）。
Unsloth 在镜像里自带，它的 `FastLanguageModel.from_pretrained` 自己实现了一条
加载/搬运路径，正是为这种场景准备的。

用法（在 **Unsloth · Fine-tuning** 镜像里）：
    python train_unsloth.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
        --data /workspace/data/sft.jsonl --max_steps 20 --max_length 1024 \
        --out /workspace/out/unsloth-smoke

注意：本脚本**未在真实实例上验证过**（Unsloth 的 API 跨版本会有变化）。
首次运行按报错修，并把修法记进 docs/notes/。
"""
import argparse
import inspect
import json
import os

import torch
from datasets import load_dataset

GB = 1024 ** 3


def mem(tag):
    print(f"[显存] {tag:22s} {torch.cuda.memory_allocated()/GB:5.2f} GB"
          f"  峰值 {torch.cuda.max_memory_allocated()/GB:5.2f} GB / 48 GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/models/Qwen2.5-32B-bnb4bit")
    ap.add_argument("--data", default="/workspace/data/sft.jsonl")
    ap.add_argument("--out", default="/workspace/out/unsloth")
    ap.add_argument("--max_length", type=int, default=1024)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--logging_steps", type=int, default=1)
    args = ap.parse_args()

    if not torch.cuda.is_available() or torch.version.hip is None:
        raise SystemExit("PyTorch 不是 ROCm 版或看不到 GPU")

    from unsloth import FastLanguageModel
    import trl

    print(f"[版本] unsloth 已加载 | trl {trl.__version__} | torch {torch.__version__}", flush=True)

    # ---------- 1. Unsloth 自己的加载器 ----------
    print("[加载] FastLanguageModel.from_pretrained 开始", flush=True)
    model, tok = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_length,
        dtype=torch.bfloat16,      # gfx1100 支持 bf16，没有 FP8
        load_in_4bit=True,
        trust_remote_code=True,
    )
    print("[加载] 返回", flush=True)
    mem("加载完底座")

    # ---------- 2. LoRA ----------
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",   # 显存换时间；卡内存紧张时必需
        random_state=42,
    )
    model.print_trainable_parameters()
    mem("挂上 LoRA")

    # ---------- 3. 数据 ----------
    ds = load_dataset("json", data_files=args.data, split="train")
    ds = ds.map(lambda r: {"text": tok.apply_chat_template(
        r["messages"], tokenize=False, add_generation_prompt=False)})
    if "messages" in ds.column_names:
        ds = ds.remove_columns(["messages"])
    n = min(200, len(ds))
    lens = sorted(len(tok(t)["input_ids"]) for t in ds["text"][:n])
    print(f"[数据] {len(ds)} 条；前 {n} 条 token 中位数 {lens[len(lens)//2]}，最大 {lens[-1]}", flush=True)

    # ---------- 4. 训练 ----------
    from trl import SFTConfig, SFTTrainer

    want = dict(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        logging_steps=args.logging_steps,
        save_strategy="no",
        bf16=True,
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to="none",
        dataset_text_field="text",
        disable_tqdm=False,
        max_length=args.max_length,
        max_seq_length=args.max_length,
    )
    params = inspect.signature(SFTConfig.__init__).parameters
    takes_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
    fields = None if takes_kwargs else set(params)
    kw = {k: v for k, v in want.items() if not fields or k in fields}
    skipped = sorted(set(want) - set(kw))
    if skipped:
        print(f"[兼容] 当前版本不接受这些参数，已跳过：{skipped}", flush=True)

    train_kw = dict(model=model, train_dataset=ds, args=SFTConfig(**kw))
    if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters:
        train_kw["processing_class"] = tok
    else:
        train_kw["tokenizer"] = tok
    trainer = SFTTrainer(**train_kw)

    trainer.train()
    mem("训练结束")

    # ---------- 5. 保存 + 记录 ----------
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    meta = {
        "engine": "unsloth",
        "model": args.model, "data": args.data, "samples": len(ds),
        "max_length": args.max_length, "samples_per_step": args.batch * args.accum,
        "lora_r": args.lora_r, "lr": args.lr,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
        "first_loss": logs[0]["loss"] if logs else None,
        "last_loss": logs[-1]["loss"] if logs else None,
        "torch": torch.__version__, "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
    }
    with open(os.path.join(args.out, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\n=== 本次运行记录 ===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
