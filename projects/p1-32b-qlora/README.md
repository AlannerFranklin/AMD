# P1 · 48 GB 单卡 QLoRA 微调（32B）

> 状态：**已在本机实例跑通链路**（1.5B 冒烟通过；32B 预量化权重加载进显存并进入训练）。
> 关键前提：**必须用预量化 4bit 权重**，不要现场量化 FP16 的 66 GB 权重——内存撑不住，
> 详见 [../../docs/notes/2026-11-28-troubleshooting.md](../../docs/notes/2026-11-28-troubleshooting.md)。

## 为什么是 QLoRA + 预量化

| 方案 | 需要的内存/显存 | 结果 |
|---|---|---|
| 32B BF16 全参 | 权重 64 G + 优化器 ≈ 250 G | ❌ |
| 32B BF16 LoRA | 权重 64 G | ❌ 装不下 |
| 32B 现场量化（FP16 → 4bit） | **66 G 先进内存** | ❌ 卡在加载 87%，实例挂掉 |
| **32B 预量化 4bit（19 G）+ QLoRA** | 权重 19 G → 显存 ≈ 18 G | ✅ 正常 |

gfx1100 **没有 FP8 硬件**，量化就停在 4bit NF4，计算用 bf16。

## 跑通步骤

```bash
# 0) 环境（新实例每次都要）
mkdir -p /workspace/{models,data,logs,out}
pip install -q --no-cache-dir peft accelerate datasets bitsandbytes trl modelscope
cd /workspace && git clone https://github.com/AlannerFranklin/AMD.git AMD   # 失败就重试 3-5 次

# 1) 磁盘自检（100 GiB 是硬上限，超了实例会被回收）
df -h /workspace

# 2) 只下 19 G 的预量化权重
modelscope download --model unsloth/Qwen2.5-32B-Instruct-bnb-4bit \
  --local_dir /workspace/models/Qwen2.5-32B-bnb4bit

# 3) 跑（先 20 步）
cd /workspace/AMD/projects/p1-32b-qlora
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODEL=/workspace/models/Qwen2.5-32B-bnb4bit
export DATA=/workspace/data/sft.jsonl
LIMIT=500 bash run.sh

# 4) 通过后正式跑一个 epoch
STEPS=-1 bash run.sh
```

## 怎么判断它在正常跑（不要看进度条）

`Loading weights 0/771` 停住是**假警报**——tqdm 在这个环境不刷新。真正的判据：

```bash
P=$(pgrep -f train_qlora.py | head -1)
cat /proc/$P/stat | awk '{print "utime="$14}'; sleep 10; cat /proc/$P/stat | awk '{print "utime="$14}'
# 10 秒涨 ~1000 ticks（=10 秒 CPU）→ 一个核跑满 → 在算
```

再配合状态栏：**VRAM ≈ 37%（≈17.7 G）、GPU 100%、RAM 70%** 就是健康。
每 5 步才打一行 loss，第一行要等 3–8 分钟。

## 验收数（每个都要记进 `docs/notes/`）

- loss 首值（**应在 1.5–3**；10 以上或 nan 说明 4bit 权重解读错了）
- loss 末值 / 是否在下降
- 峰值显存（`run_meta.json` 里的 `peak_vram_gb`）
- 每步耗时（`x s/it`）→ 用来估正式训练预算

## 踩坑速查

| 现象 | 处理 |
|---|---|
| `Config name is missing` | `CONFIG=coig_pc`（或 wiki / zhihu / finance…） |
| `warmup_ratio` 之类 TypeError | 脚本已按版本动态构造参数，更新代码即可 |
| `GnuTLS recv error` | 重试 3–5 次；`git config --global http.version HTTP/1.1` |
| 加载时无声很久 | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` |
| 盘满 / 实例消失 | `df -h /workspace`；`rm -f /workspace/swapfile`；一次只放一个模型 |
| `py-spy` Permission denied | 容器禁 ptrace，改用 `utime` 判活 |

完整清单见 [../../docs/notes/2026-11-28-troubleshooting.md](../../docs/notes/2026-11-28-troubleshooting.md)。
