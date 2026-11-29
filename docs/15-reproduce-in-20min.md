# 新实例上 20 分钟复现今天的成果

> 前提：`E:\AMD-artifacts\2026-11-29-glaive-8156\` 里的四个文件已到手。
> 复现目标：**在同一批 906 题上拿回 93.05% 的严格 schema 正确率**。

## 时间预算

| 步骤 | 耗时 | 说明 |
|---|---|---|
| ① 启动实例 + clone 代码 | 3 分钟 | 走 gh-proxy |
| ② 重下底座 19 GB | 5 分钟 | ModelScope，比上传快 |
| ③ 上传/恢复 adapter + 数据 | 3–8 分钟 | **取决于走本地上传还是 ModelScope** |
| ④ 校验 sha256 | 10 秒 | 必须与 manifest 一致 |
| ⑤ 复跑 100 题评估 | 5 分钟 | 数字应回到 93% ±2 pt |
| **合计** | **≈ 20 分钟** | 其中 5 分钟是等下载 |

## 完整命令序列

### ① 代码（3 分钟）

```bash
cd /workspace && rm -rf AMD
for i in 1 2 3 4; do
  git clone -q https://gh-proxy.org/https://github.com/AlannerFranklin/AMD.git AMD && break; sleep 5
done
cd AMD && git log --oneline -1
```

### ② 底座（5 分钟）

```bash
mkdir -p /workspace/{models,data,out,results,artifacts}
modelscope download --model unsloth/Qwen2.5-32B-Instruct-bnb-4bit \
  --local_dir /workspace/models/Qwen2.5-32B-bnb4bit
du -sh /workspace/models/Qwen2.5-32B-bnb4bit      # 约 19G
```

### ③ 产物（上传 tgz 到实例，或从 ModelScope 拉）

**方式 A：JupyterLab 上传**（把本机 tgz 拖进 `/workspace`）
```bash
cd /workspace
tar -xzf results-906.tgz            # 带出 data/ out/ results/ AMD/docs/notes/
mkdir -p /workspace/data /workspace/out
cp data/glaive_*.jsonl /workspace/data/ 2>/dev/null
cp -r out/glaive-lora /workspace/out/ 2>/dev/null
```

**方式 B：ModelScope**（推荐长期用）
```bash
modelscope download --model <你的用户名>/glaive-lora --local_dir /workspace/artifacts
tar -xzf /workspace/artifacts/glaive-lora-adapter-*.tgz -C /workspace/out
```

### ④ 校验（10 秒，别跳）

```bash
sha256sum /workspace/out/glaive-lora/adapter_model.safetensors
# 期望：ba96bb040bac74c13b6a82ac37e31d54b9d95ae9292710a26f24683c722f3329
```

不一致就说明传输损坏，重新上传——**别硬跑**。

### ⑤ 复跑验证（5 分钟）

```bash
cd /workspace/AMD/projects/p3-structured
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python eval_glaive.py \
  --model /workspace/models/Qwen2.5-32B-bnb4bit \
  --adapter /workspace/out/glaive-lora \
  --data /workspace/data/glaive_test.jsonl --limit 100 \
  --out /workspace/results/verify_100.jsonl
```

**判据**：前 100 题的严格 schema 正确率应在 **90% ± 3 pt**（全量 906 题是 93.05%）。

## 复现失败的排查顺序

| 症状 | 原因 | 处理 |
|---|---|---|
| sha256 不一致 | 传输损坏 | 重传，别用被截断的包 |
| 加载时报 repo id 格式错 | 模型目录不存在 | 检查 `ls /workspace/models/Qwen2.5-32B-bnb4bit` |
| 加载卡在 `_materialize_copy` | transformers 版本变了 / GPU 坏状态 | 用同版本（记录在 env.json）；重启实例 |
| 评估数字偏低 5+ pt | 数据不一致 | 用包里的 `data/glaive_test.jsonl`，别重新生成 |
| 评估数字偏高 | 用了训练集做测试 | 确认是 `glaive_test.jsonl` |

## 想"接着训练"而不是只复现

包里有 `checkpoint-1020/`（含 optimizer/scheduler/rng），可以无损续训：

```bash
cd /workspace/AMD/projects/p1-32b-qlora
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LOAD_WORKERS=sync \
python train_qlora.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
  --data /workspace/data/glaive_train.jsonl --max_length 1024 \
  --epochs 1 --resume 1 --out /workspace/out/glaive-lora
```

前提：`/workspace/out/glaive-lora/` 里要有 checkpoint-1020 与 `trainer_state.json`。
