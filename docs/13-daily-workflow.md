# 每天 20 小时额度怎么用：跨天的正确姿势

> 平台限制：每人每天最多兑换 20 小时 GPU 时间，实例销毁后 `/workspace` 全丢。
> 本文说明"每天开机 → 干活 → 带走什么 → 关机"的标准流程。

## 核心原则：不要传模型，只传中间产物

| 内容 | 大小 | 每天传吗 | 理由 |
|---|---|---|---|
| 32B bnb-4bit 模型 | 19 GB | ❌ | 上传远比 `modelscope download` 慢（5 分钟） |
| **LoRA adapter** | ~270 MB | ✅ | 评估/部署/续训都要它 |
| **checkpoint-N** | ~600 MB/个 | 仅续训时 | **唯一能无损续训的东西**（含 optimizer state） |
| 训练数据 jsonl | ~10 MB | ✅ | 省得重新生成 |
| results / 报告 / 日志 | <5 MB | ✅ | 走 Git 最省事 |

**关键**：`adapter_model.safetensors` **不能**用来续训——它只有权重，没有优化器状态，续训会 loss 跳变。

## 更推荐的用法：每天跑一个"独立实验"

跨天续训同一个实验有风险（数据一致性、checkpoint 版本）。而你的真实需求是**多组对照**：

| 天 | 实验 | 耗时 | 产物 |
|---|---|---|---|
| D1 | 2000 条 QLoRA | 2.1 h | adapter + 四口径 |
| D2 | 4000 条 QLoRA | 4.3 h | adapter + 四口径 |
| D3 | 8156 条 QLoRA（已完成） | 8.3 h | adapter + 四口径 |
| D4 | 14B vs 32B 对照 | 2 h | 成本-效果对比 |
| D5 | BF16 vs 4bit（14B） | 2 h | 量化代价 |

**每天开机 → 跑一组 → `artifacts.sh pack` → 下载 → 销毁。** 组与组之间只通过"结果数字"关联，不需要恢复训练状态。

## 标准 SOP

### 开机（5 分钟）

```bash
# 1) 恢复现场（如果前一天打了包，先上传到实例再解）
bash /workspace/AMD/tools/artifacts.sh restore /workspace/artifacts-1129.tgz

# 2) 重下模型（每次都要，5 分钟）
modelscope download --model unsloth/Qwen2.5-32B-Instruct-bnb-4bit \
  --local_dir /workspace/models/Qwen2.5-32B-bnb4bit

# 3) 自检
df -h /workspace | tail -1
python -c "import torch;print(torch.version.hip, torch.cuda.is_available())"
```

### 关机前（1 分钟）

```bash
cd /workspace/AMD
bash tools/artifacts.sh pack            # 不带 checkpoint，约 280 MB
# 需要续训才加：bash tools/artifacts.sh pack --with-ckpt

# 然后 JupyterLab 文件浏览器 → /workspace → 右键 tgz → Download
# 确认下载成功后再销毁实例
```

### 恢复后接着做

```bash
# 评估已有适配器（不用重训）
python /workspace/AMD/projects/p3-structured/eval_glaive.py \
  --model /workspace/models/Qwen2.5-32B-bnb4bit \
  --adapter /workspace/out/glaive-lora \
  --data /workspace/data/glaive_test.jsonl --limit 100
```

## 如果确实需要跨天续训

1. 打包时加 `--with-ckpt`（每个 checkpoint 约 600 MB）
2. 第二天 restore 后，确认 `out/glaive-lora/checkpoint-*/trainer_state.json` 存在
3. 用 `RESUME=1` 重跑：

```bash
RESUME=1 nohup bash /workspace/AMD/projects/p3-structured/run_all.sh >/dev/null 2>&1 &
```

脚本会自动发现 checkpoint 并续训（`发现 N 个 checkpoint，自动续训`）。

## 积分预算表（按 20 h/天）

| 用途 | 小时 | 说明 |
|---|---|---|
| 模型下载 | 0.1 | 不占 GPU 计算，但实例在计费 |
| 数据准备 + 审计 | 0.1 | |
| 基线评估（100 题） | 0.15 | |
| **训练 8156 条** | **8.3** | 最贵的一项 |
| 微调后评估（100 题） | 0.15 | |
| 余量 | ~11 | 可以再跑一组 2000 条的对照 |

**一天完全够跑"1 个 8 小时实验 + 1 个 2 小时对照实验"，不必跨天续训。**
