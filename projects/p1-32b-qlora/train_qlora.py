"""train_qlora.py —— 在 48 GB 单卡上做 QLoRA 微调（4bit 权重 + LoRA 适配器）。

为什么是 QLoRA：32B 的 BF16 权重是 64 GB，装不下；4bit 之后约 18 GB，才留得出
激活和优化器的空间。详见 docs/05-plan-300h.md §2 的显存预算表。

用法（实例里，先用 --max_steps 20 冒烟）：
    python train_qlora.py --model <模型目录或 id> --data /workspace/data/sft.jsonl \
        --max_steps 20 --out /workspace/out/smoke
    # 冒烟通过后再跑正式的，去掉 --max_steps

跑之前先确认：
    python -c "import torch;print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
    # 必须是 ROCm 版 torch，否则后面全是白忙

本脚本未在真实 gfx1100 实例上验证过；API 已对 trl 的版本差异做了兼容，
但首次运行请按报错修，并把修法记进 docs/notes/。
"""
import argparse
import inspect
import json
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

GB = 1024 ** 3


def mem(tag):
    a = torch.cuda.memory_allocated() / GB
    r = torch.cuda.max_memory_allocated() / GB
    print(f"[显存] {tag:24s} 当前 {a:5.2f} GB  峰值 {r:5.2f} GB / 48 GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--data", default="/workspace/data/sft.jsonl")
    ap.add_argument("--out", default="/workspace/out/qlora")
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1, help=">0 时只跑这么多步（冒烟用）")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    args = ap.parse_args()

    if not torch.cuda.is_available() or torch.version.hip is None:
        raise SystemExit("PyTorch 不是 ROCm 版或看不到 GPU。别 pip install torch，重开实例。")

    try:
        import peft, transformers, trl
        print(f"[版本] trl {trl.__version__} | transformers {transformers.__version__} | peft {peft.__version__}")
        print(f"[版本] torch {torch.__version__} | hip {torch.version.hip}")
    except Exception as e:  # 版本打印失败不影响训练
        print(f"[版本] 读取失败：{e}")

    # ---------- 1. 4bit 量化加载 ----------
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,   # gfx1100 支持 bf16，不支持 FP8
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    mem("加载完 4bit 权重")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # ---------- 2. LoRA ----------
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    mem("挂上 LoRA")

    # ---------- 3. 数据：预先渲染成 text，绕开各版本 trl 的模板差异 ----------
    ds = load_dataset("json", data_files=args.data, split="train")

    def render(row):
        text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        return {"text": text}

    ds = ds.map(render, remove_columns=[c for c in ds.column_names if c != "text"])
    lengths = [len(tok(t)["input_ids"]) for t in ds["text"][:200]]
    lengths.sort()
    p50 = lengths[len(lengths) // 2] if lengths else 0
    print(f"[数据] {len(ds)} 条；前 200 条 token 中位数 {p50}，最大 {max(lengths) if lengths else 0}")
    if p50 > args.max_length:
        print(f"[警告] 中位数 {p50} 超过 max_length={args.max_length}，大量样本会被截断。"
              f"考虑调大 max_length（显存允许时）或换更短的数据。")

    # ---------- 4. 训练 ----------
    # 参数名在不同 trl/transformers 版本里会变（max_length vs max_seq_length、
    # warmup_ratio vs warmup_steps……）。这里按"当前版本接受哪些参数"挑，
    # 而不是赌某个版本的 API——否则换镜像就报 TypeError。
    params = inspect.signature(SFTConfig.__init__).parameters
    takes_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
    fields = None if takes_kwargs else set(params)

    desired = {
        "output_dir": args.out,
        "per_device_train_batch_size": args.batch,
        "gradient_accumulation_steps": args.accum,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "logging_steps": 5,
        "save_strategy": "no",
        "bf16": True,
        "gradient_checkpointing": True,
        "optim": "adamw_torch",   # LoRA 参数很少；bnb 8bit 优化器在 ROCm 上更易出问题
        "report_to": "none",
        "dataset_text_field": "text",
    }
    # 序列长度：新版本叫 max_length，老版本叫 max_seq_length
    desired["max_length" if (fields is None or "max_length" in fields) else "max_seq_length"] = args.max_length
    # warmup：有的版本只留 warmup_steps
    if fields is None or "warmup_ratio" in fields:
        desired["warmup_ratio"] = 0.03
    elif "warmup_steps" in fields:
        desired["warmup_steps"] = 5

    if fields is None:
        cfg_kwargs, dropped = desired, []
    else:
        cfg_kwargs = {k: v for k, v in desired.items() if k in fields}
        dropped = sorted(set(desired) - set(cfg_kwargs))
    if dropped:
        print(f"[兼容] 当前 trl/transformers 版本不接受这些参数，已跳过：{dropped}")

    cfg = SFTConfig(**cfg_kwargs)

    trainer_kw = dict(model=model, train_dataset=ds, args=cfg)
    if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters:
        trainer_kw["processing_class"] = tok
    else:
        trainer_kw["tokenizer"] = tok
    trainer = SFTTrainer(**trainer_kw)

    trainer.train()
    mem("训练结束")

    # ---------- 5. 保存 + 记录（复现用）----------
    os.makedirs(args.out, exist_ok=True)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    meta = {
        "model": args.model,
        "data": args.data,
        "samples": len(ds),
        "max_length": args.max_length,
        "batch": args.batch,
        "accum": args.accum,
        "effective_batch": args.batch * args.accum,
        "lora_r": args.lora_r,
        "lr": args.lr,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
        "first_loss": logs[0]["loss"] if logs else None,
        "last_loss": logs[-1]["loss"] if logs else None,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
    }
    with open(os.path.join(args.out, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\n=== 这次运行的记录（必须存进仓库，跨会话才可比）===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\n适配器已保存到 {args.out}")
    print("下一步：把 run_meta.json 抄进 docs/notes/，把 /workspace 里的适配器推到 Git 或对象存储。")
    print("别忘了：rcc instance delete --yes")


if __name__ == "__main__":
    main()
