"""env_snapshot.py —— 记录"这次实验用的确切软件环境"，补齐可复现性的最后一环。

为什么需要：run_meta.json 只记了 torch/hip。但同样的 torch 版本下，
transformers 5.24.0 和 5.24.1 的加载路径行为可能不同（我们踩过：多线程物化死锁、
参数名 max_seq_length 被移除）。所以**库版本必须与产物一起存档**。

用法（在实例上，训练/评估后跑一次）：
    python tools/env_snapshot.py --out /workspace/artifacts/env.json
    python tools/env_snapshot.py --out /workspace/AMD/projects/p3-structured/meta/env-1129.json

输出：JSON，包含 python/torch/ROCm/transformers/trl/peft/bitsandbytes/datasets 版本、
GPU 型号与 gfx、显存、CPU 核数、内存、以及 pip 里关键包的完整版本串。
"""
import argparse
import json
import os
import platform
import subprocess
import sys

KEYS = ["torch", "transformers", "trl", "peft", "bitsandbytes", "datasets",
        "accelerate", "tokenizers", "safetensors", "numpy", "modelscope", "huggingface_hub"]


def pip_versions():
    out = {}
    try:
        txt = subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"],
                             capture_output=True, text=True, timeout=120).stdout
        for line in txt.splitlines():
            for k in KEYS:
                if line.lower().startswith(k.lower() + "=="):
                    out[k] = line.split("==", 1)[1].strip()
    except Exception as e:
        out["_error"] = str(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/artifacts/env.json")
    args = ap.parse_args()

    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": pip_versions(),
    }

    try:
        import torch
        info["torch_build"] = torch.__version__
        info["hip"] = getattr(torch.version, "hip", None)
        info["cuda_build"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = {
                "name": p.name,
                "gfx": getattr(p, "gcnArchName", None),
                "vram_gb": round(p.total_memory / 1024 ** 3, 2),
                "compute_units_or_wgp": p.multi_processor_count,
            }
        info["cuda_available"] = torch.cuda.is_available()
    except Exception as e:
        info["torch_error"] = str(e)

    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    info["mem_total_gb"] = round(int(line.split()[1]) / 1024 ** 2, 1)
                    break
    except Exception:
        pass

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print(f"已写入 {args.out}")
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
