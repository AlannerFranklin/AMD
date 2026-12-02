# 已验证可用的模型仓库（ModelScope）

> 验证方式：2026-11-28 在本机跑 `git ls-remote --heads https://www.modelscope.cn/<id>.git`，
> 有 refs 才算存在。**不是搜出来的，是查过的。**
>
> 为什么全走 ModelScope：实例访问 HuggingFace 很慢/会挂，ModelScope 稳定在 30–150 MB/s。

## 32B（当前主线，QLoRA 微调）

| 仓库 | 大小 | 用途 |
|---|---|---|
| **`unsloth/Qwen2.5-32B-Instruct-bnb-4bit`** | ≈ 19 G（4 分片） | **微调用这个**。已是 NF4 4bit，加载时不需要 66 G 的 FP16 进内存 |
| `Qwen/Qwen2.5-32B-Instruct` | ≈ 66 G（17 分片） | FP16 原始权重。**这台机器装不下它的加载过程**（内存不够），只用于自己跑量化的场景 |
| `Qwen/Qwen2.5-32B-Instruct-AWQ` | ≈ 19 G | **只能推理**，AWQ 是带校准的推理专用量化，peft 不能穿过它的 kernel 训练 |
| `Qwen/Qwen2.5-32B-Instruct-GPTQ-Int4` | ≈ 19 G | **只能推理**，同上 |

## 70B（推理优化赛道，S3）

| 仓库 | 大小 | 用途 |
|---|---|---|
| `Qwen/Qwen2.5-72B-Instruct-AWQ` | ≈ 40 G | vLLM 部署首选（48 G 显存刚好，KV 剩 1–3 G） |
| `Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4` | ≈ 40 G | 同上，AWQ 与 GPTQ 可做对照 |
| `unsloth/Qwen2.5-72B-Instruct-bnb-4bit` | ≈ 40 G | 想用 transformers/bnb 直接跑时用（70B **无法微调**，只能推理） |

## 14B / 小模型（保底、对照、自己跑量化）

| 仓库 | 大小 | 用途 |
|---|---|---|
| `Qwen/Qwen2.5-14B-Instruct` | ≈ 28 G | 保底方案：内存/磁盘都够，一次必过；也是"自己跑 AWQ/GPTQ"的合适规模（量化需要 FP16 全量） |
| `Qwen/Qwen2.5-1.5B-Instruct` | ≈ 3 G | 冒烟验证 pipeline 专用 |

## 下载命令模板

```bash
modelscope download --model <id> --local_dir /workspace/models/<短名>
```

**下之前先 `df -h /workspace`**：100 GiB 是硬上限，超了实例直接被回收。
一次只放一个模型，换模型前先删旧的。

### 14B 4bit（2026-12-02 用 ModelScope API 确认可用）

| repo id | 大小 | 说明 |
|---|---|---|
| `unsloth/Qwen2.5-14B-Instruct-bnb-4bit` | **8.4 GB**（2 个 safetensors，4bit/U8+BF16） | 14B 对照实验用；底座 `Qwen/Qwen2.5-14B-Instruct`，apache-2.0 |

**验证方法（推荐）**：直接查 API，不要用 `git ls-remote`：

```bash
curl -s https://www.modelscope.cn/api/v1/models/unsloth/Qwen2.5-14B-Instruct-bnb-4bit | head -c 300
# 返回 {"Code":200,...} 就是存在
```

> `git ls-remote https://www.modelscope.cn/<id>.git` 对不存在的 id 和存在的 id 都返回失败，
> 不能用作存在性判断（2026-12-02 踩过）。