# P2 · 数学微调闭环（GSM8K）

> 目标：**先证明"微调有用"这件事你会做**，再谈差异化。
> 这一步产出的东西和别人相似，但它是入场券：没有客观指标，后面所有结论都不成立。

## 为什么先做数学

| 任务 | 评估 | 为什么先做/后做 |
|---|---|---|
| **数学（GSM8K）** | 答案精确匹配，一条正则搞定 | **先做**：评估最干净、最快出结论 |
| 代码（HumanEval） | 跑单测，客观但要装执行环境 | 后做：更值钱，成本更高 |
| 结构化抽取 | JSON 字段匹配 | 顺带做：agent 线的前置 |

## 三条命令跑完闭环

```bash
cd /workspace/AMD/projects/p2-math-sft

# 1) 准备数据（GSM8K train，约 7.5k 条，取 5000）
python prep_gsm8k.py --out /workspace/data/math_sft.jsonl --limit 5000

# 2) 基线评估（未微调，全量 1319 题 ≈ 1.8 小时）
python eval_gsm8k.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
  --out /workspace/results/gsm8k_base.jsonl

# 3) 微调（复用 P1 的训练脚本）
cd ../p1-32b-qlora
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LOAD_WORKERS=sync \
python train_qlora.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
  --data /workspace/data/math_sft.jsonl --max_length 1024 \
  --epochs 1 --logging_steps 5 --out /workspace/out/math-qlora

# 4) 微调后评估（同一脚本、同一参数）
cd ../p2-math-sft
python eval_gsm8k.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
  --adapter /workspace/out/math-qlora \
  --out /workspace/results/gsm8k_ft.jsonl
```

## 时间账（必须先算清，否则会白烧积分）

| 环节 | 耗时 | 说明 |
|---|---|---|
| 数据准备 | 1 分钟 | 下载 GSM8K 7.5k 条 |
| **基线评估（1319 题）** | **≈ 1.8 小时** | 32B 4bit 约 5 秒/题 |
| 微调 1 epoch（5000 条） | **≈ 5.5 小时** | 625 步 × 31.5 秒 |
| **微调后评估（1319 题）** | **≈ 1.8 小时** | 同脚本同参数 |

**合计 ≈ 9 小时**。所以：**评估要比训练更早规划**，一次会话里把"基线评估 + 训练 + 微调后评估"连着跑完，别分三次开机。

调试期用 `--limit 100`（约 8 分钟）看趋势，定稿再用全量。

## 结论可信的四个前提

1. **同一个脚本评两个模型**，中间不改任何参数
2. **答案提取只用一条正则**（`#### <数字>`），不用大模型当裁判
3. **先存逐题明细再算分**，挂了不用重跑
4. **报告里写清**：训练集是 GSM8K train，测试集是 GSM8K test，**无重叠**

## 验收

- [ ] 基线准确率（Qwen2.5-32B-Instruct 原始，0-shot 直出）记录在案
- [ ] 微调后准确率提高（哪怕只有 1–2 个百分点，也要是真的）
- [ ] 逐题明细可复查（`results/gsm8k_*.jsonl`）
- [ ] 报告里写明"训练/测试集无重叠"

## 之后接什么

- 代码生成（HumanEval + MBPP）
- 结构化抽取（Glaive Function Calling v2）
- 然后是差异化：**A 量化链闭合** / **C 蒸馏对照** / **B kernel 提速**（见 `docs/09-optimization-backlog.md`）
