# 2026-11-28 QLoRA 冒烟通过（1.5B）

## 环境（实例实测，Base 镜像）

| 项 | 值 |
|---|---|
| GPU | AMD Radeon Graphics / **gfx1100** / 48.0 GB |
| torch | 2.10.0+rocm7.2.4.git3d3aa833 |
| hip | 7.2.53211 |
| trl / transformers / peft | **1.19.0 / 5.24.0 / 0.22.0** |
| Python | 3.12（`/opt/venv`） |
| `/workspace` | 98 G，可用 93 G |

## 冒烟结果（Qwen2.5-1.5B-Instruct，4bit + LoRA r=16）

```
4bit 权重加载     峰值 1.10 GB
挂上 LoRA         峰值 1.94 GB
训练 20 步        峰值 2.07 GB
trainable params  18,464,768 / 1,562,179,072 = 1.18%
耗时              53.46 s（2.67 s/it，bs=1 × accum=8）
loss              4.619 → 2.415 → 1.282 → 0.951
```

## 这组数字说明了什么

1. **链路全通**：bitsandbytes 的 4bit 量化在 ROCm 7.2 上正常，LoRA 挂载、chat template、
   梯度检查点、SFTTrainer 全部跑通。这条是 Base 镜像最大的不确定性，已排除。
2. **2.67 s/it 是"假快"**：冒烟数据是我生成的小样本，token 中位数只有 **63**。
   真实指令数据中位数会到 300–800 token，**单步耗时会涨 5–10 倍**，别拿这个数估预算。
3. **版本适配生效**：`[兼容] 当前版本不接受这些参数，已跳过：['max_seq_length']` ——
   正是预期的行为（新版本只认 `max_length`）。
4. **两个告警不用管**：
   - `torch_dtype` deprecated → 换 `dtype` 即可，不影响结果；
   - `gradient_checkpointing` deprecated（v5 改名 `activation_checkpointing`）→ 只是警告。

## 待办

- [ ] 32B 跑 20 步，记峰值显存与 s/it（预期权重 ≈18 GB，峰值 25–30 GB）
- [ ] 若峰值 > 35 GB：先降 `max_length`（2048 → 1024），再降 batch
- [ ] 正式训练先用 500 条试水（约 63 步），确认 loss 正常下降再放大到 5000 条
- [ ] 把每次的 `run_meta.json` 追加到本目录，跨会话才可比
## 新实例实测（第二个实例，2026-11-28）

| 项 | 值 |
|---|---|
| `/workspace` | 100 G（32B 权重约 66 G，装完剩 34 G） |
| 宿主内存 | `free` 显示 503 G（是宿主，不是配额） |
| `swapon` | **Operation not permitted** —— 容器无权限，别浪费时间 |
| 内存探针 | **bytearray 连续吃到 40 GB 无异常** → 内存不是瓶颈 |

结论：上一个实例崩在"加载还差约 10% 完成"的位置，**不是内存不够**，
更可能是把量化后的权重批量搬到显存时驱动层出的问题。
**硬约束是磁盘 100 GiB，不是内存也不是 VRAM。** 磁盘账本：

| 项 | 占用 |
|---|---|
| 32B BF16 权重（17 分片） | ≈ 66 G |
| 未启用的 swapfile（已废弃） | 32 G ← 就是它把盘打穿的 |
| 1.5B 冒烟模型 | 3 G（用完删） |
| 训练产物（LoRA 适配器） | < 1 G |

所以规矩只有三条：**不建 swap、只留一个模型、下载前先 `df -h /workspace`**。
`run.sh` 现在会在可用空间 < 8 G 时直接拒绝启动。