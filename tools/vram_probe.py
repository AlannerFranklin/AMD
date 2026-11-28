"""vram_probe.py —— 测这张卡在这个容器里到底能用多少显存。

为什么要有它：32B 的 4bit 权重约 18 GB，如果容器实际只给到 16 GB，
加载到 87% 时就会崩（我们已经在实例上遇到过两次"加载快结束时实例挂了"）。
先花 2 分钟把可用显存测出来，比反复崩溃+重启便宜得多。

用法：
    python tools/vram_probe.py          # 逐 GB 分配，到 46 GB 停
    python tools/vram_probe.py --step 2 --limit 48
"""
import argparse
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=1, help="每次分配多少 GB")
    ap.add_argument("--limit", type=int, default=46, help="最多分到多少 GB 就停")
    args = ap.parse_args()

    if not torch.cuda.is_available() or torch.version.hip is None:
        sys.exit("[fail] PyTorch 不是 ROCm 版，或看不到 GPU")

    p = torch.cuda.get_device_properties(0)
    total = p.total_memory / 1024 ** 3
    print(f"设备: {p.name} | {getattr(p, 'gcnArchName', '?')} | torch 报总显存 {total:.1f} GB")
    print(f"分配步长 {args.step} GB，上限 {args.limit} GB\n")

    chunks = []
    got = 0
    try:
        while got + args.step <= args.limit:
            chunks.append(torch.empty(args.step * 1024 ** 3, dtype=torch.uint8, device="cuda"))
            got += args.step
            if got % max(4, args.step * 2) == 0:
                print(f"  已分配 {got:2d} GB（峰值 {torch.cuda.max_memory_allocated()/1024**3:.1f} GB）",
                      flush=True)
    except RuntimeError as e:
        print(f"\n[结果] 在 {got} GB 处分配失败 —— 可用显存约 {got} GB")
        print(f"       报错：{str(e).splitlines()[0][:160]}")
    else:
        print(f"\n[结果] 干净分到 {got} GB 没报错")

    print(f"[显存] 峰值 {torch.cuda.max_memory_allocated()/1024**3:.1f} GB / 报的总量 {total:.1f} GB")
    print()
    print("怎么用这个结果：")
    print("  ≥ 40 GB  -> 32B 4bit（约 18 GB）没问题，问题不在显存")
    print("  20-40 GB -> 32B 4bit 能跑，但别开大 batch / 长序列")
    print("  < 18 GB  -> 32B 塞不进去，换 14B（约 9 GB）或更小的模型")


if __name__ == "__main__":
    main()
