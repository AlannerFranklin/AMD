# 模型权重怎么留：归档策略与恢复流程

> 训练好的东西必须留，但**留什么、怎么校验、怎么恢复**要制度化。
> 核心结论：**adapter 是资产，底座不是**——底座可以从公开仓库精确重下，
> 而 adapter 的重建代价是 8 小时 GPU 时间。

## 1. 留什么：只要 adapter，不要整个模型

| 内容 | 大小 | 留吗 | 理由 |
|---|---|---|---|
| **LoRA adapter**（`adapter_model.safetensors` + `adapter_config.json`） | ~203 MB | ✅ **核心资产** | 重训要 8 小时；评估/部署/继续训练都靠它 |
| 底座模型 32B bnb-4bit | 19 GB | ❌ | `modelscope download` 5 分钟精确复现（同一 repo id 即同一权重） |
| 合并后的完整模型（merge 后） | 19 GB+ | ❌ | 需要时用 adapter + 底座 5 分钟 merge 出来，没必要存 |
| 训练数据 | ~10 MB | ✅ | 小，且决定可复现性 |
| 评估结果 / run_meta / 报告 | < 5 MB | ✅ | 证明这版权重产出了那个数字 |
| **optimizer state / checkpoint** | 600 MB/个 | 仅"继续训练"时要 | 我们后续实验都是独立跑，不需要 |

## 2. 复现的三要素（缺一不可）

adapter 单独存在**无法复现**，必须三者绑定：

1. **底座模型的精确 id**：`unsloth/Qwen2.5-32B-Instruct-bnb-4bit`
2. **LoRA 配置**：`r=16, lora_alpha=32, target_modules=[q,k,v,o,gate,up,down]_proj`
3. **权重文件 + sha256**

`tools/save_adapter.sh` 会把这三样自动写进一个 `manifest.json`，并打出 sha256。

## 3. 标准归档流程

```bash
# 训练/评估做完后
bash /workspace/AMD/tools/save_adapter.sh /workspace/out/glaive-lora

# 产出三样：
#   /workspace/artifacts/glaive-lora.manifest.json
#   /workspace/artifacts/glaive-lora-adapter-MMDD.tgz   (~203 MB)
#   屏幕上打印的 sha256
```

然后：

```bash
# ① 下载到本机（JupyterLab 右键 Download，或 scp）
# ② 本机留两份：D:\download\ 一份 + E:\AMD-artifacts\ 一份
# ③ 可选：传 ModelScope 做第三份（国内快、可长期）
```

## 4. 恢复并验证（下一天开机）

```bash
# 1) 重下底座（5 分钟）
modelscope download --model unsloth/Qwen2.5-32B-Instruct-bnb-4bit \
  --local_dir /workspace/models/Qwen2.5-32B-bnb4bit

# 2) 解包 adapter
mkdir -p /workspace/out
tar -xzf glaive-lora-adapter-MMDD.tgz -C /workspace/out

# 3) 校验（必须和 manifest 里的 sha256 一致）
sha256sum /workspace/out/glaive-lora/adapter_model.safetensors

# 4) 复跑 100 题评估，确认数字能回来（±2 pt 内即为一致）
python /workspace/AMD/projects/p3-structured/eval_glaive.py \
  --model /workspace/models/Qwen2.5-32B-bnb4bit \
  --adapter /workspace/out/glaive-lora \
  --data /workspace/data/glaive_test.jsonl --limit 100
```

**第 4 步是关键**：只校验 sha256 只能证明文件没坏，**复跑评估才能证明整条链路可复现**。

## 5. 想让 adapter 变成"能直接部署的模型"

两种做法，按需选：

| 做法 | 命令 | 产物 | 适合 |
|---|---|---|---|
| **运行时加载 adapter** | vLLM/PEFT 直接指定 adapter 目录 | 底座 + adapter | 灵活、省磁盘 |
| **合并进权重** | `peft` 的 `merge_and_unload()` | 一个完整模型目录 | 部署简单，但体积 19 GB |

合并参考（在实例上跑）：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

BASE = "/workspace/models/Qwen2.5-32B-bnb4bit"
ADP  = "/workspace/out/glaive-lora"
m = AutoModelForCausalLM.from_pretrained(BASE, device_map="cpu")
m = PeftModel.from_pretrained(m, ADP)
m = m.merge_and_unload()          # 合并
m.save_pretrained("/workspace/out/glaive-merged")
AutoTokenizer.from_pretrained(BASE).save_pretrained("/workspace/out/glaive-merged")
```

> 注意：合并 32B 需要约 64 GB 内存/磁盘，这台机器**内存不够**（≈50 GB）。
> 要合并就用 14B 做，或者只在部署时"运行时加载 adapter"。

## 6. 已有资产登记

| 日期 | adapter | 底座 | 数据 | 结果 | 位置 |
|---|---|---|---|---|---|
| 2026-11-28 | `qlora-smoke`（COIG 500 条，数据混合，结论已降级） | Qwen2.5-32B bnb-4bit | COIG-CQIA coig_pc 500 | 仅作链路验证 | 实例已销毁 |
| **2026-11-29** | **`glaive-lora`（8156 条，正式结果）** | 同上 | Glaive 8156 | **严格 schema 93.05%（906 题）** | 见下表 |

### 2026-11-29 正式产物的存放位置

本机目录：**`E:\AMD-artifacts\2026-11-29-glaive-8156\`**（含 `INDEX.md` 索引）

| 文件 | 大小 | 内容 |
|---|---|---|
| `glaive-lora-adapter-1129.tgz` | 1397.5 MB | adapter **+ 2 个 checkpoint**（可续训） |
| `glaive-lora.manifest.json` | <1 KB | 底座 id / LoRA 配置 / 权重 sha256 |
| `results-906.tgz` | 202.6 MB | 906 题评估结果 + 报告 + 日志摘录 |
| `results-100-sample.tgz` | 0.08 MB | 早期 100 题版本（历史） |

**adapter 权重 sha256**（必须与 manifest 一致）：

```
ba96bb040bac74c13b6a82ac37e31d54b9d95ae9292710a26f24683c722f3329
```

**待办**：

- [ ] 第二份本机副本（另一块盘/网盘）——防单盘故障
- [ ] 上传 ModelScope 作为第三份备份（1.4 GB 传不了 GitHub）
- [ ] 下次开机做一次"恢复 + 复跑 100 题"，确认可复现性

### 2026-11-29 追加产物（同日第二次训练）

| 产物 | 说明 |
|---|---|
| `out/glaive-lora-2000` | 用 **2000 条**训练的 adapter（250 步），用于"数据量-效果"对照 |
| 训练成本 | 峰值 23.65 GB · loss 0.3416 → 0.0981 · 约 2.0 小时 |
| 评估状态 | 200 题评估跑到 **41/200** 被中断（实例时长用尽），支持断点续跑 |

**已上传 ModelScope**（第二份备份，实例上拉取快）：

- 仓库：`https://www.modelscope.ai/models/alannerfranklin/glaive-lora-qwen25-32b`
- 内容：`results-906.tgz`（adapter + 数据 + 结果，212 MB）+ manifest + 模型卡

**本机归档**：`E:\AMD-artifacts\2026-11-29-glaive-8156\`（含 INDEX.md）