# 一条命令跑完全流程（睡觉版）

## 你要做的只有两步

**第一步：启动实例**（表单照这个选，别改）

| 项 | 选什么 |
|---|---|
| 部署类型 | Notebook |
| 规格 | 1 GPU · 16 核 · 55 GB |
| 镜像 | PyTorch · Stable（或 Unsloth · Fine-tuning） |
| 自动销毁 | **8 小时** |
| 工作区存储 | **临时（默认，98 GiB）** ← 不要选持久化，那个只有 25 GiB |

**第二步：粘贴两条命令，然后去睡**

```bash
cd /workspace && for i in 1 2 3 4 5; do git clone -q https://github.com/AlannerFranklin/AMD.git AMD && break; sleep 5; done

nohup bash /workspace/AMD/projects/p3-structured/run_all.sh > /dev/null 2>&1 &
```

就这样。全部跑完大约 **2.5 小时**（含下载、评估、训练）。

## 它到底按什么顺序做什么

| 阶段 | 内容 | 时间 | 失败会怎样 |
|---|---|---|---|
| 0 preflight | 磁盘 ≥40G、torch 是 ROCm 版、GPU 可见 | 10 秒 | **终止**并说明原因 |
| 1 deps | 装 peft/accelerate/datasets/bnb/trl/modelscope（**不碰 torch**） | 3 分钟 | 自动 pip 装 |
| 2 repo | clone 或 pull 本仓库 | 10 秒 | 重试 5 次 |
| 3 model | 下 32B bnb-4bit（19 G，已存在则跳过） | 5 分钟 | **终止**（磁盘/网络问题） |
| 4 data | 造 Glaive 数据（约 8156/906）+ **审计** | 1 分钟 | **审计不过就终止** |
| 5 baseline | 基线评估（四口径，100 题） | 5 分钟 | 超时跳过，报告标注 |
| 6 train | 微调前 2000 条 × 1 epoch | **约 2.1 小时** | **终止**并提示检查 GPU 状态 |
| 7 eval-ft | 微调后评估（同 100 题） | 5 分钟 | 超时跳过 |
| 8 report | 生成对比报告 + 把结果推到 Git | 10 秒 | 结果文件仍留在本地 |

## 醒来后看这三样

```bash
# ① 全流程日志的最后 40 行
tail -40 $(ls -t /workspace/logs/pipeline-*.log | head -1)

# ② 自动生成的对比报告
cat /workspace/AMD/docs/notes/REPORT-*.md

# ③ 训练成本
cat /workspace/out/glaive-lora/run_meta.json
```

报告里会有一张**四口径对比表**和一句自动判定的结论，形如：

> 严格 schema 正确率提升 +62.0 pt，而语义正确率只提升 +8.0 pt。
> → 说明这次 SFT 补的是**输出契约（schema 服从性）**，不是模型的基础能力。

## 中途想看进度（可选）

```bash
# 全流程日志
tail -f $(ls -t /workspace/logs/pipeline-*.log | head -1)

# 训练阶段的 loss 心跳（每 10 步一行）
bash /workspace/AMD/tools/watch_training.sh

# 判活（不看进度条）
bash /workspace/AMD/tools/alive.sh train_qlora.py
```

## 断点续跑

每完成一个阶段，脚本会往 `/workspace/state.json` 写一行。**中断后重新执行同一条命令**，
已完成的阶段会跳过（模型已下、数据已有、训练产物已存在都会识别）。
想全部重跑就加 `FORCE=1`。

## 时间不够的两种跑法

```bash
# 只到基线为止（约 15 分钟）
SKIP_TRAIN=1 nohup bash /workspace/AMD/projects/p3-structured/run_all.sh >/dev/null 2>&1 &

# 缩短训练（1000 条 ≈ 1 小时）
TRAIN_N=1000 nohup bash /workspace/AMD/projects/p3-structured/run_all.sh >/dev/null 2>&1 &
```

## 注意事项

1. **不要用 `kill -9` 中断训练**——会把 GPU 弄坏，之后任何 `.to("cuda")` 都挂。要停就 `Ctrl-C`。
2. **别选持久化 workspace**：只有 25 GiB，放不下 19 G 的模型。
3. **自动销毁设 8 小时**：脚本约 2.5 小时完成，留足余量；别设 3 天（最多烧 73 积分）。
4. 训练产物（LoRA 适配器 + run_meta + 结果）脚本会自动推到 Git；**销毁前先确认最后一条 push 成功**。
