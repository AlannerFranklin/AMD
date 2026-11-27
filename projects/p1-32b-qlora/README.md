# P1 · 48 GB 单卡 QLoRA 微调 32B

> 目标：**先在 40 分钟内证明能跑，再花几小时证明效果好。**
> 直接开正式训练然后 OOM，是最常见的烧积分方式。

## 为什么必须是 QLoRA

| 方案 | 32B 显存 | 48 GB 单卡 |
|---|---|---|
| BF16 全参训练 | 权重 64 GB + 优化器状态 ≈ 250 GB | ❌ |
| BF16 LoRA | 权重 64 GB | ❌ 装不下 |
| **4bit QLoRA** | 权重 ≈ 18 GB + 激活/优化器 ≈ 6–10 GB | ✅ 约 25–30 GB |

gfx1100 **没有 FP8 硬件**，所以量化就停在 4bit（NF4），计算用 bf16。别去追 FP8。

## 40 分钟跑通

```bash
# 1) 起实例：镜像选 Unsloth · Fine-tuning（自带 bnb/peft/trl）
#    或 PyTorch · Stable（自己 pip 装 peft trl datasets，别装 torch）

# 2) 进项目
cd /workspace/AMD/projects/p1-32b-qlora

# 3) 拿模型（选一条）
export MODEL=Qwen/Qwen2.5-32B-Instruct                  # 外网通时
export MODEL=/workspace/models/Qwen2.5-32B-Instruct     # 已用 modelscope 下载好时

# 4) 先冒烟：20 步，证明 pipeline 通
bash run.sh

# 5) 看显存和 loss 都正常，再跑正式
STEPS=-1 bash run.sh
```

模型下载（外网不通时用魔搭）：

```bash
pip install -U modelscope
modelscope download --model Qwen/Qwen2.5-32B-Instruct --local_dir /workspace/models/Qwen2.5-32B-Instruct
```

> 32B 的 BF16 权重约 64 GB，**25 GB 的持久 workspace 放不下**。三条路：
> ① 用 100 GB 档；② 只留 4bit 量化版本（约 18 GB）；③ 每次开机重下（慢，且吃积分）。
> 建议 ①，一次配好长期用。

## 显存怎么分配（心里要有这张表）

| 项 | 32B QLoRA 大致占用 |
|---|---|
| 4bit 权重 | ≈ 18 GB |
| LoRA 参数 + 优化器状态 | ≈ 1–2 GB（r=16 全 linear） |
| 激活（bs=1, seq=2048, 开梯度检查点） | ≈ 3–5 GB |
| CUDA/ROCm 上下文与碎片 | ≈ 2–3 GB |
| **合计** | **≈ 25–30 GB**，余量够你加 batch 或加序列长度 |

调参优先级：**先加 seq（2048 → 4096）**，再加 batch（1 → 2 → 4），最后才动 LoRA rank。
每次只动一个，并把峰值显存记下来——这张曲线本身就是交付物。

## 常见报错

| 报错 | 原因 | 处理 |
|---|---|---|
| `torch.cuda.is_available()` False | 装了 CUDA 版 torch | 重开实例；requirements 里删掉 torch |
| `bnb` 相关 ImportError | 镜像没带 bitsandbytes | 用 Unsloth 镜像，或 `pip install bitsandbytes`（ROCm 版） |
| 显存 OOM 在第一步 | 序列太长或一次加载了 fp32 | `--max_length 1024`、确认 `torch_dtype=bfloat16` |
| loss 一直是常数 | 数据渲染错（模板不对/空 assistant） | `head -2 sft.jsonl` 人工看；检查 `apply_chat_template` 输出 |
| 下载卡住 | HF 不通 | 用 `HF_ENDPOINT=https://hf-mirror.com` 或魔搭 |
| 训练极慢 | 没开梯度检查点或 seq 过长 | 确认 `gradient_checkpointing=True` |

## 必须留下的证据（不然这段 GPU 时间白花）

1. `run_meta.json`（脚本自动生成）：样本数 / max_length / 有效 batch / LoRA r / lr / **峰值显存** / 首末 loss
2. 一张**显存-序列长度**曲线（seq 1024/2048/4096 各跑 20 步，记峰值）
3. 一张**吞吐-有效 batch**曲线（bs×accum 组合）
4. 一次真实的 OOM 或异常，以及你怎么定位的（这条比成功记录值钱）

## 和"别人也做微调"的区别在哪

不是"我微调了 32B"，而是：

- **显存预算表**：为什么 32B 只能 QLoRA，18 GB 权重之后剩下的 30 GB 花在哪；
- **边界**：seq 提到多少、batch 提到多少会崩，崩的时候报什么错；
- **跨栈对照**（可选，1–2 小时）：把同一份数据、同一个 adapter 配置在本机 16 GB 卡上跑 7B，
  对比"每 GB 显存能换多少吞吐"——这是别人写不出来的那句话。
