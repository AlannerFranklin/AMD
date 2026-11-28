"""train_qlora.py —— 48 GB 单卡上的 QLoRA 微调（4bit 权重 + LoRA 适配器）

兼容版：SFTConfig 的参数按"当前安装版本接受哪些"动态挑，不赌某个版本的 API。

用法:
    python train_qlora.py --model <目录或id> --data /workspace/data/sft.jsonl \
        --max_steps 20 --out /workspace/out/smoke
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
    print(f"[显存] {tag:22s} 当前 {a:5.2f} GB  峰值 {r:5.2f} GB / 48 GB")


def build_cfg(args):
    """只传当前 SFTConfig 认识的参数，避免跨版本 TypeError。"""
    params = inspect.signature(SFTConfig.__init__).parameters
    takes_kwargs = any(p.kind == p.VAR_KEYWORD for p in params.values())
    fields = None if takes_kwargs else set(params)

    want = {
        "output_dir": args.out,
        "per_device_train_batch_size": args.batch,
        "gradient_accumulation_steps": args.accum,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "logging_steps": args.logging_steps,
        "save_strategy": "steps" if args.save_steps > 0 else "no",
        "bf16": True,
        "gradient_checkpointing": True,
        "optim": "adamw_torch",
        "report_to": "none",
        "dataset_text_field": "text",
        "save_steps": args.save_steps if args.save_steps > 0 else 500,
        "save_total_limit": 2,
        "disable_tqdm": False,          # 关键：默认会被禁掉，导致训练期间前端毫无输出、像卡死
        "warmup_steps": 5,
        "max_length": args.max_length,
        "max_seq_length": args.max_length,
    }
    kw = {k: v for k, v in want.items() if not fields or k in fields}
    skipped = sorted(set(want) - set(kw))
    if skipped:
        print(f"[兼容] 当前版本不接受这些参数，已跳过：{skipped}")
    return SFTConfig(**kw)


def install_load_workers():
    """绕过 transformers 5.x 的并发加载（在 ROCm 上会死锁）。

    transformers 5.24 的 core_model_loading 用线程池把张量并发拷到设备：
        GLOBAL_WORKERS = min(4, os.cpu_count() or 4)
        thread_pool = ThreadPoolExecutor(max_workers=GLOBAL_WORKERS)
        _materialize_copy: tensor = tensor[...]; tensor.to(device=device, dtype=dtype)
    实测在 gfx1100 + ROCm 7.2 上，4 个线程并发 H2D 会卡死（栈全停在 _materialize_copy，
    显存停止增长）。

    LOAD_WORKERS=sync  -> 把 ThreadPoolExecutor 换成同步执行器（任务在主线程立即跑完）
    LOAD_WORKERS=1     -> 只把线程数降到 1（仍是同一个池）
    """
    mode = os.environ.get("LOAD_WORKERS")
    if not mode:
        return
    try:
        import transformers.core_model_loading as cml
        if mode == "sync":
            from concurrent.futures import Future

            class _SyncExecutor:
                def __init__(self, *args, **kwargs):   # 调用方会传 max_workers=...
                    pass

                def submit(self, fn, *a, **k):
                    fut = Future()
                    try:
                        fut.set_result(fn(*a, **k))
                    except BaseException as e:  # 把异常交给调用方，由它 future.result() 抛出
                        fut.set_exception(e)
                    return fut

                def shutdown(self, *a, **k):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            cml.ThreadPoolExecutor = _SyncExecutor
            print("[调试] LOAD_WORKERS=sync：模型加载改为主线程同步执行", flush=True)
        else:
            cml.GLOBAL_WORKERS = int(mode)
            print(f"[调试] 加载线程数 GLOBAL_WORKERS={mode}", flush=True)
    except Exception as e:
        print(f"[调试] 设置 LOAD_WORKERS 失败（{mode}）：{e}", flush=True)


def main():
    # DEBUG_STACKS=1：每 60 秒把所有线程的 Python 调用栈打进日志。
    # 用途：容器里 py-spy 用不了（ptrace 被禁），这是唯一能看到"它到底卡在哪个函数"的办法。
    # 只在调试时开，正常训练不要开（日志会变长）。
    if os.environ.get("DEBUG_STACKS") == "1":
        import faulthandler
        faulthandler.dump_traceback_later(60, repeat=True)
        print("[调试] DEBUG_STACKS=1：每 60 秒打印一次线程栈", flush=True)

    install_load_workers()

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--data", default="/workspace/data/sft.jsonl")
    ap.add_argument("--out", default="/workspace/out/qlora")
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--logging_steps", type=int, default=5, help="每多少步打一行 loss；调试时设 1")
    ap.add_argument("--four_bit", choices=["1", "0"], default="1",
                    help="1=QLoRA 4bit 底座（省显存但在 RDNA3 上慢）；0=BF16+LoRA（显存够时快很多）")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--save_steps", type=int, default=0,
                    help="每多少步存一次 checkpoint（0=不存）。长跑必须设，比如 200")
    ap.add_argument("--resume", choices=["0", "1"], default="0",
                    help="1=从输出目录里最新的 checkpoint 续训")
    ap.add_argument("--device_map", choices=["single", "auto"], default="single",
                    help="single=整个模型压到 GPU0；auto=让 transformers 自己分片（加载路径不同，内存峰值更低）")
    args = ap.parse_args()

    if not torch.cuda.is_available() or torch.version.hip is None:
        raise SystemExit("PyTorch 不是 ROCm 版或看不到 GPU。别 pip install torch，重开实例。")

    import peft
    import transformers
    import trl
    print(f"[版本] trl {trl.__version__} | transformers {transformers.__version__} | peft {peft.__version__}")
    print(f"[版本] torch {torch.__version__} | hip {torch.version.hip}")

    use_4bit = args.four_bit == "1"
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,   # gfx1100 支持 bf16，没有 FP8
        bnb_4bit_use_double_quant=True,
    ) if use_4bit else None
    print("[底座] " + ("4bit QLoRA（省显存，但在 RDNA3 上反量化很慢）" if use_4bit
                       else "BF16 + LoRA（吃显存，但没有反量化开销，通常快很多）"))
    # 路径不存在时 transformers 会把它当 HuggingFace 仓库名，报的错
    # （"Repo id must be in the form ..."）完全看不出真实原因，这里提前拦一下。
    if args.model.startswith("/") and not os.path.isdir(args.model):
        raise SystemExit(
            f"[fail] 模型目录不存在：{args.model}\n"
            f"       这台实例的 /workspace 可能不是持久盘，模型没跟过来。重新下载：\n"
            f"       pip install -q modelscope\n"
            f"       modelscope download --model unsloth/Qwen2.5-32B-Instruct-bnb-4bit --local_dir {args.model}"
        )
    if not os.path.isfile(args.data):
        raise SystemExit(
            f"[fail] 数据文件不存在：{args.data}\n"
            f"       用 run.sh 会自动生成，或手动：python prep_data.py --out {args.data}"
        )

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs = dict(
        quantization_config=bnb,
        device_map={"": 0} if args.device_map == "single" else "auto",
        # LEGACY_LOAD=1 走旧式顺序加载：绕开 transformers 5.x 的多线程物化路径
        low_cpu_mem_usage=(os.environ.get("LEGACY_LOAD") != "1"),
        trust_remote_code=True,
    )
    # 4bit 预量化权重在盘上是 uint8 打包的。若这里再传 torch_dtype=bfloat16，
    # transformers 会对每个张量做 .to(dtype=bf16)，对 bnb 打包权重等于触发解包/重量化：
    # 实测表现是 GPU 100%、显存卡在 ~17.7 GB、read_bytes 恒为 0。
    # 所以 4bit 路径默认不传 dtype。
    if os.environ.get("NO_DTYPE", "1" if use_4bit else "0") == "1":
        print("[加载] 不传 torch_dtype（4bit 打包权重不做 dtype 转换）", flush=True)
    else:
        load_kwargs["torch_dtype"] = torch.bfloat16
        print("[加载] torch_dtype=bfloat16", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    print("[加载] from_pretrained 返回" + ("（LEGACY_LOAD=1 顺序加载）" if os.environ.get("LEGACY_LOAD") == "1" else "（多线程物化）"), flush=True)
    mem("加载完底座权重")
    if use_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    mem("挂上 LoRA")

    ds = load_dataset("json", data_files=args.data, split="train")
    ds = ds.map(lambda r: {"text": tok.apply_chat_template(
        r["messages"], tokenize=False, add_generation_prompt=False)})
    if "messages" in ds.column_names:
        ds = ds.remove_columns(["messages"])
    n = min(200, len(ds))
    lens = sorted(len(tok(t)["input_ids"]) for t in ds["text"][:n])
    print(f"[数据] {len(ds)} 条；前 {n} 条 token 中位数 {lens[len(lens)//2]}，最大 {lens[-1]}")
    if lens[len(lens) // 2] > args.max_length:
        print(f"[警告] 数据中位数超过 max_length={args.max_length}，会大量截断。")

    cfg = build_cfg(args)
    tk = {"model": model, "train_dataset": ds, "args": cfg}
    if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters:
        tk["processing_class"] = tok
    else:
        tk["tokenizer"] = tok
    trainer = SFTTrainer(**tk)

    trainer.train(resume_from_checkpoint=True if args.resume == "1" else None)
    mem("训练结束")

    os.makedirs(args.out, exist_ok=True)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    meta = {
        "model": args.model, "data": args.data, "samples": len(ds),
        "max_length": args.max_length, "batch": args.batch, "accum": args.accum,
        "effective_batch": args.batch * args.accum, "lora_r": args.lora_r, "lr": args.lr,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
        "first_loss": logs[0]["loss"] if logs else None,
        "last_loss": logs[-1]["loss"] if logs else None,
        "torch": torch.__version__, "hip": torch.version.hip,
        "device": torch.cuda.get_device_name(0),
    }
    with open(os.path.join(args.out, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("\n=== 本次运行记录（存进仓库，跨会话才可比）===")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"\n适配器已保存到 {args.out}")
    print("别忘了：rcc instance delete --yes")


if __name__ == "__main__":
    main()
