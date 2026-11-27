#!/usr/bin/env python3
"""probe.py —— 开机第一件事：把"这台机器到底多快"变成可复现的数字。

在 Radeon Cloud 实例里跑：

    python tools/probe.py            # 默认 1 GB 数组做 DRAM 带宽测试
    python tools/probe.py --quick    # 小规模，30 秒内跑完，先确认能跑

只依赖 PyTorch（镜像自带 ROCm 版）。**不要 pip install torch。**

它做四件事：
  1. 打印设备卡（型号 / gfx / 总显存 / CU 数 / ROCm 与 torch 版本）
  2. 实测显存带宽：分"小数组(32 MB, 可能命中 96 MB Infinity Cache)"与
     "大数组(1 GB, 走 DRAM)"两档，并对照 W7900 的 864 GB/s 理论峰值
  3. 实测 FP32 与 FP16 matmul 吞吐（hipBLAS），对照 61 / 106 TFLOPS 理论峰值
  4. 打印一行可直接粘进 docs/probe.md 的 Markdown 表格

注意：小数组那档数字会**高于** DRAM 峰值，那不是测错了，是 Infinity Cache 在起作用。
这正是 docs/02-porting.md 里 vector_add 那条口径警告的实证。
"""

import argparse
import platform
import sys
import time

import torch

# W7900 / W7900D (gfx1100) 官方峰值。只用于算"占峰值比"，不影响实测。
THEORY = {
    "gfx1100": {"bw_gbs": 864.0, "fp32_tflops": 61.3, "fp16_tflops": 106.0},
}


def hr(title):
    print()
    print("=" * 68)
    print(title)
    print("=" * 68)


def device_card():
    hr("设备卡")
    if not torch.cuda.is_available():
        print("!! PyTorch 看不到 GPU。")
        print("   常见原因：1) 装成了 CUDA 版 torch（pip install torch）")
        print("             2) 实例没挂 GPU  3) 当前用户无 /dev/kfd 权限")
        sys.exit(2)

    p = torch.cuda.get_device_properties(0)
    hip = getattr(torch.version, "hip", None)
    info = {
        "name": p.name,
        "gcnArchName": getattr(p, "gcnArchName", "?"),
        "total_vram_gb": round(p.total_memory / 1024**3, 1),
        "compute_units(MPCount)": p.multi_processor_count,
        "torch": torch.__version__,
        "hip": hip or "(CUDA build!)",
        "python": platform.python_version(),
        "host": platform.node(),
    }
    for k, v in info.items():
        print(f"  {k:24s} {v}")

    if hip is None:
        print("\n!! torch.version.hip 为空 —— 这是 CUDA 版 PyTorch，不是 ROCm 版。")
        print("   重开一个实例，别自己 pip install torch。")
        sys.exit(2)

    print("\n  提示：multi_processor_count 在 gfx1100 上报的是 WGP 数(48)，")
    print("        rocminfo 报的是 CU 数(96)。写 grid 大小时要说清是哪个口径。")

    arch = info["gcnArchName"].split(":")[0] if info["gcnArchName"] else ""
    return info, arch


def timed(fn, warmup=3, reps=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def bandwidth(nbytes, label, arch):
    """copy_ 一次 = 读 nbytes + 写 nbytes。"""
    n = nbytes // 4  # float32
    a = torch.empty(n, dtype=torch.float32, device="cuda")
    b = torch.empty(n, dtype=torch.float32, device="cuda")
    a.uniform_()
    sec = timed(lambda: b.copy_(a), warmup=3, reps=10 if nbytes >= 256 * 1024**2 else 20)
    gbs = (2 * nbytes) / sec / 1e9
    peak = THEORY.get(arch, {}).get("bw_gbs")
    pct = f"{gbs / peak * 100:5.1f}% of {peak:.0f} GB/s" if peak else ""
    print(f"  {label:28s} {gbs:8.1f} GB/s   ({sec*1e3:7.2f} ms/copy)  {pct}")
    del a, b
    torch.cuda.empty_cache()
    return gbs


def matmul_tflops(dtype, n, reps, arch):
    a = torch.randn(n, n, dtype=dtype, device="cuda")
    b = torch.randn(n, n, dtype=dtype, device="cuda")
    sec = timed(lambda: torch.matmul(a, b), warmup=5, reps=reps)
    tflops = (2 * n**3) / sec / 1e12
    tag = "fp32" if dtype == torch.float32 else "fp16"
    peak = THEORY.get(arch, {}).get(f"{tag}_tflops")
    pct = f"{tflops / peak * 100:5.1f}% of {peak:.0f} TFLOPS" if peak else ""
    print(f"  {tag} matmul {n}x{n}x{n:<6d} {tflops:8.1f} TFLOPS ({sec*1e3:7.2f} ms)  {pct}")
    del a, b
    torch.cuda.empty_cache()
    return tflops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="小规模，30 秒内跑完")
    args = ap.parse_args()

    info, arch = device_card()

    hr("显存带宽（copy_ 实测，已含读写两程）")
    print(f"  目标架构 {arch or '未知'}；理论峰值 {THEORY.get(arch, {}).get('bw_gbs', '?')} GB/s")
    small = 32 * 1024**2
    big = (64 if args.quick else 1024) * 1024**2
    bw_small = bandwidth(small, f"小数组 {small//1024**2} MB (可能命中 IC)", arch)
    bw_big = bandwidth(big, f"大数组 {big//1024**2} MB (走 DRAM)", arch)
    if bw_small > bw_big * 1.05:
        print("\n  ^ 小数组明显更快，说明 Infinity Cache(96 MB) 在起作用。")
        print("    对外报数字时必须写清 working set 大小，否则不可比。")

    hr("matmul 吞吐（hipBLAS / hipBLASLt）")
    n = 2048 if args.quick else 4096
    reps = 5 if args.quick else 20
    fp32 = matmul_tflops(torch.float32, n, reps, arch)
    try:
        fp16 = matmul_tflops(torch.float16, n, reps, arch)
    except Exception as e:  # 某些镜像 fp16 路径可能有问题，不影响主结论
        print(f"  fp16 跳过：{type(e).__name__}: {e}")
        fp16 = None

    hr("可直接粘进 docs/probe.md 的一行")
    fp16_cell = f"{fp16:.1f} TFLOPS" if fp16 else "-"
    print(
        f"| {info['name']} | {info['gcnArchName']} | {info['total_vram_gb']} GB "
        f"| {bw_big:.0f} GB/s | {fp32:.1f} TFLOPS | {fp16_cell} |"
    )
    print()
    print("  表头：| 型号 | gfx | 显存 | 实测带宽(1GB档) | 实测FP32 | 实测FP16 |")
    print("  记完账记得销毁实例：rcc instance delete --yes")


if __name__ == "__main__":
    main()
