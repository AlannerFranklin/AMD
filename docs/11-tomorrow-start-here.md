# 明天从这里开始（新实例启动手册）

> 写于 2026-11-28 21:30，当前实例是 **20 小时临时实例，今晚会被重置**。
> 本文是"明天换新实例后，从零开始继续"的完整手册。
> **今天（11-28）的定位是试错：把能踩的坑踩完，把不该走的路排除掉。**

---

## 0. 先明确一个决策：为什么不用持久化 workspace

| 工作区类型 | 容量 | 适合放什么 | 结论 |
|---|---|---|---|
| **临时（默认）** | **98 GiB** | 32B FP16(66G) / 32B bnb-4bit(19G) / 14B(28G) 都放得下 | ✅ **训练必须用这个** |
| 持久化 | **仅 25 GiB** | 只能放代码、小数据、适配器 | ❌ **放不下任何 14B 以上的模型** |

**所以标准打法是**：

- 模型放**临时盘**，每次开机重下（32B bnb-4bit 19 G，约 5 分钟）
- **代码和数据脚本走 Git**（`git clone` 一条命令）
- 训练产出（LoRA 适配器 + `run_meta.json` + 评估结果）**训练完立刻推到 Git 或 scp 回本机**，否则销毁即失

这就是为什么"固定 workspace"不可行——25 GB 连一个 14B 的 BF16 都放不下。

---

## 1. 启动表单怎么选（每一条都别改）

| 项 | 选什么 | 原因 |
|---|---|---|
| 部署类型 | **Notebook** | 要终端 |
| 规格 | **1 GPU · 16 核 · 55 GB** | 只有这一档 |
| 镜像 | **PyTorch · Stable**（或 Unsloth · Fine-tuning） | Base 也行；Unsloth 镜像里其实没装 unsloth 包和 bnb，别指望 |
| 自动销毁 | **8 小时** | 训练 2–3 小时够用；别选 3 天（最多烧 73 积分） |
| 工作区存储 | **临时（默认，98 GiB）** | 见上面第 0 节 |

---

## 2. 开机后的完整序列（复制粘贴，按顺序）

### ① 环境（约 3 分钟）

```bash
mkdir -p /workspace/{models,data,logs,out,results}
pip install -q --no-cache-dir peft accelerate datasets bitsandbytes trl modelscope
cd /workspace && for i in 1 2 3 4 5; do git clone https://github.com/AlannerFranklin/AMD.git AMD && break; sleep 5; done
cd /workspace/AMD && git log --oneline -1

# 关键自检：torch 必须是 ROCm 版
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())"
# 期望：2.10.0+rocm7.2.x / 7.2.5xxxx / True
```

### ② 下载模型（约 5 分钟，19 G）

```bash
modelscope download --model unsloth/Qwen2.5-32B-Instruct-bnb-4bit \
  --local_dir /workspace/models/Qwen2.5-32B-bnb4bit
du -sh /workspace/models/Qwen2.5-32B-bnb4bit     # 约 19G 才算好
```

### ③ 造 Glaive 数据（约 1 分钟）

```bash
cd /workspace/AMD/projects/p3-structured
python prep_glaive.py --limit 20000 \
  --out-train /workspace/data/glaive_train.jsonl \
  --out-test  /workspace/data/glaive_test.jsonl
# 期望：保留率 ≈45%，train ≈8156 / test ≈906
```

### ④ 数据审计（必须过三条判据）

```bash
python /workspace/AMD/tools/audit_dataset.py --data /workspace/data/glaive_train.jsonl --show 3
# 期望：JSON 100% / 函数调用 100% / prompt 集中度 100% / 判定 [OK]
```

### ⑤ 基线评估（5 分钟，**决定后面怎么走**）

```bash
python eval_glaive.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
  --data /workspace/data/glaive_test.jsonl --limit 100 \
  --out /workspace/results/glaive_base_100.jsonl
```

---

## 3. 决策树：基线出来后怎么走

按「端到端正确率」分三支：

| 基线端到端 | 含义 | 下一步 |
|---|---|---|
| **> 90%** | Glaive 全是简单工具（查新闻、算 BMI），32B 已饱和 | **换难子集**（参数 ≥ 3 的调用），在难子集上重跑基线 |
| **70–90%** | 有空间 | 直接训练 2000 条，然后同口径评估 |
| **< 70%** | 空间很大 | 同样训练，预期提升明显 |

**难子集构造**（如果基线 > 90% 就执行）：

```bash
python - <<'PY'
import json
def hard(src, dst, min_args=3):
    n = tot = 0
    with open(src) as f, open(dst, "w") as g:
        for line in f:
            r = json.loads(line); tot += 1
            a = json.loads(r["messages"][-1]["content"])["arguments"]
            if isinstance(a, dict) and len(a) >= min_args:
                g.write(line); n += 1
    print(dst, n, "/", tot)
hard("/workspace/data/glaive_train.jsonl", "/workspace/data/glaive_train_hard.jsonl")
hard("/workspace/data/glaive_test.jsonl",  "/workspace/data/glaive_test_hard.jsonl")
PY
```

---

## 4. 训练（先 2000 条，约 2.1 小时）

**为什么不是全部 8156 条**：8156 / 8 = 1020 步 × 30.7 秒 ≈ **8.7 小时**，会撞上 8 小时自动销毁。
先训 2000 条（250 步 ≈ 2.1 小时），拿到"微调前后"的对照，再决定要不要放大。

```bash
head -2000 /workspace/data/glaive_train.jsonl > /workspace/data/glaive_train_2k.jsonl

cd /workspace/AMD/projects/p1-32b-qlora
nohup env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LOAD_WORKERS=sync \
  MODEL=/workspace/models/Qwen2.5-32B-bnb4bit \
  DATA=/workspace/data/glaive_train_2k.jsonl \
  STEPS=-1 LIMIT=2000 MAXLEN=1024 FOUR_BIT=1 LOG_STEPS=10 \
  OUT=/workspace/out/glaive-lora \
  bash run.sh > /dev/null 2>&1 &

# 另一个终端看日志
bash /workspace/AMD/tools/watch_training.sh
```

**三个必须记的数字**：`train_loss` 首末、`s/it`、`peak_vram_gb`（写在 `run_meta.json` 里）。

---

## 5. 微调后评估（同口径，别改参数）

```bash
cd /workspace/AMD/projects/p3-structured
python eval_glaive.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
  --adapter /workspace/out/glaive-lora \
  --data /workspace/data/glaive_test.jsonl --limit 100 \
  --out /workspace/results/glaive_ft_100.jsonl
```

**对比 `glaive_base_100.jsonl` 和 `glaive_ft_100.jsonl` 的两个 summary**：

- `parse_rate`（JSON 可解析率）
- `name_acc`（函数名准确率）
- `all_acc`（**端到端正确率，主指标**）

---

## 6. 关机前必须做的三件事

```bash
# ① 把产出推到 Git（适配器小，可直接进 Git；大的用 scp 拉回本机）
cd /workspace/AMD
cp /workspace/out/glaive-lora/run_meta.json projects/p3-structured/run_meta_$(date +%m%d).json
cp /workspace/results/glaive_*.summary.json projects/p3-structured/ 2>/dev/null
git add -A && git commit -m "glaive 微调结果：$(date +%m%d)" && git push

# ② 确认没有后台任务在跑
pgrep -af "train_qlora|eval_" || echo "干净"

# ③ 销毁实例（闲置照扣积分）
# 控制台点销毁，或：rcc instance delete --yes
```

---

## 7. 今天的成果清单（试错换来的）

### 跑通并拿到硬数字

| 成果 | 数字 |
|---|---|
| 32B QLoRA 完整 epoch | 63 步 / **32 分 13 秒** / 30.69 s/step / 峰值显存 **24.15 GB** |
| 训练吞吐 | **≈ 80 token/s**，≈ 15.8 TFLOPS（**约 15% 峰值**） |
| 4bit 底座显存 | **17.90 GB**（权重）+ LoRA 后 21.30 GB |
| GSM8K 全量基线 | **94.01%（1240/1319）**，格式遵循 99.9%，耗时 224 分钟 |
| GSM8K 错误解剖 | 79 错 = **59 纯推理** + 20 算到过但收尾写错；**0 解析失败** |

### 被证伪的判断（今天最值钱的部分）

| 曾经的判断 | 真相 |
|---|---|
| "单步 5 分钟、一个 epoch 5 小时" | 是 **GPU 被 `kill -9` 打断后进入坏状态**造成的假象；真实 30.7 秒/步 |
| "微调学会了实体标注" | 500 条训练集里实体样本只有 **16 条**且全在训练内；结论降级为"模仿风格" |
| "GSM8K 能证明微调有效" | 32B 基线已 94%，**天花板**，无空间 |
| "coig_pc 是干净数据" | 审计显示：自然语言 61.6% / JSON 36.6% / 实体 3.2%，答案中位数 **22 字符** |

### 环境硬约束（写下来省得再踩）

| 约束 | 表现 | 应对 |
|---|---|---|
| `/workspace` 临时盘 98 GiB | 超了就整机被回收 | 下载前 `df -h`，一次只放一个模型 |
| 持久盘只有 25 GiB | 放不下任何 14B+ 模型 | 用临时盘 + Git 同步 |
| 不能 `swapon` | `Operation not permitted` | 别建 swapfile（只会占盘把盘打穿） |
| 不能 `ptrace` | `py-spy` 失败 | 判活用 `/proc/<pid>/stat` 的 `utime` |
| `kill -9` 会弄坏 GPU | 之后任何 `.to("cuda")` 都挂 | **中断训练用 Ctrl-C** |
| tqdm 在非 TTY 下自动禁用 | 进度条永远 0/771 | 看 `utime` 或 `LOG_STEPS=1` 的 loss 行 |
| GitHub 不稳 | `GnuTLS` / 503 | 重试 3–5 次；git 代理配置要清掉 |
| transformers 5.x API 变动 | `warmup_ratio` 等报错 | 脚本已按版本动态构造参数 |

### 新增工具（明天直接用）

- `tools/audit_dataset.py` —— **训练前数据审计**（三条判据：形态 ≥80% / 答案 ≥50 字符 / prompt 集中度 ≥50%）
- `projects/p3-structured/` —— Glaive 数据准备（45.3% 保留率）+ 三级指标评估
- `projects/p1-32b-qlora/` —— 训练（4bit/bf16 双模式）、GSM8K 评估、实体 F1 评估
- `tools/tf_distill.py` —— Token Factory 造蒸馏数据（断点续传 + 429 退避）

---

## 8. 三条方法论（比任何数字都重要）

1. **训练前必须做数据审计。** 三项判据任一不达标，训完的结论无法解释——今天就是活例子。
2. **先测基线，再训练。** 基线到了天花板（GSM8K 94%），再怎么训都是噪声。
3. **解析外部数据前，先打印一条原始样本。** 今天同一个脚本改了 4 次才通，全部原因都是"猜格式"：
   正则抓嵌套 JSON → 括号扫描遇转义 → 只取首轮 → 单引号 arguments。
   **一次 `print(repr(sample))` 能省 2 小时。**

---

## 9. 开机自检 5 条（贴在终端边上）

```bash
df -h /workspace                                # 98G 临时盘
python -c "import torch;print(torch.version.hip)"   # ROCm，不是 None
pgrep -af "train_qlora|eval_" || echo 无残留进程
rocm-smi --showmeminfo vram | grep -m1 Used     # 应只剩几十 MB
cd /workspace/AMD && git log --oneline -1       # 代码是最新的
```
---

## 10. Glaive 基线：失败模式已解剖（2026-11-28 晚，100 条）

严格口径下函数名准确率 **2%、端到端 0%**——但拆开看，**问题不是"不认识函数"，而是"不服从输出契约"**：

| 失败模式 | 条数 | 含义 |
|---|---|---|
| **只给参数、没写函数名** | **53** | 完全知道该调什么、参数也对，只是没包 `{"name":...}` |
| 无 JSON（直接回答 / 编造函数返回结果） | 21 | 干脆不调用，或幻觉出结果 |
| 多包一层（`{"action": {...}}`） | 17 | schema 层级错 |
| 字段名错（`function`/`parameters`） | 8 | 用了别家约定 |
| 格式正确 | **1** | 严格口径下唯一一条 |

**结论：这是"格式对齐"问题，不是"能力不足"问题。** 而格式对齐正是小样本 SFT 最擅长的事。

因此评估要同时报四个口径（`eval_glaive.py` 已实现）：

| 指标 | 含义 | 预期 |
|---|---|---|
| JSON 可解析率 | 会不会吐 JSON | ≈79% |
| **语义正确率** | 参数对就算对，不管 schema | 待测（**这是真实能力的下限**） |
| 端到端正确率 | 归一化 schema 后全对 | 待测 |
| **严格 schema 正确率** | 键名必须就是 `name`/`arguments` | ≈0–1% |

**明天的核心论证**：微调后如果"严格 schema"从 ~1% 涨到 X%，而"语义正确率"只涨 Y 个百分点（Y≪X），
就证明 **SFT 在这里补的是格式契约，不是模型能力**——这比"我微调了一个模型"有说服力得多。
### 基线四口径实测（100 条，2026-11-28 21:50）

```
JSON 可解析率   0.7900  (79/100)
函数名准确率     0.1500  (15/100)
端到端（归一化）  0.1200  (12/100)
严格 schema 正确 0.0000  ( 0/100)   ← 明天的主指标
语义正确率       0.2200  (22/100)
输出形态：no_call 53 ｜ not_dict 21 ｜ named 16 ｜ args_only 10
```

**形态的真实含义（比第一次分类更准）**：

| 形态 | 条数 | 含义 |
|---|---|---|
| `no_call` | **53** | 输出了 JSON，但既无函数名也不是参数——**多数是编造了函数返回值**（如 `{"books": [...]}`） |
| `not_dict` | 21 | 连 JSON 都没有，纯文字回答 |
| `named` | 16 | 用了 `name/arguments`，其中 15 个函数名正确 |
| `args_only` | 10 | 只给参数、没写函数名 |

→ **74%（53+21）根本没在"发起调用"**，而是把任务当成"回答问题"。

**所以明天的预期**：

| 指标 | 基线 | 微调后目标 |
|---|---|---|
| 严格 schema | 0.00 | **0.50–0.80**（主指标） |
| 端到端（归一化） | 0.12 | 0.30–0.50 |
| 语义正确率 | 0.22 | 0.25–0.40（涨幅应明显小于 schema） |

**论证成立的条件**：严格 schema 大涨、语义小涨 → 证明 SFT 补的是**输出契约**而非**模型能力**。
如果两者同幅度上涨，说明数据里还有语义层面的信息，结论要改写成"既有格式对齐也有能力提升"。
---

## 11. 额度真实情况（2026-11-29 更正）

之前误判为"只剩 9 小时"。真实情况：

- 控制台显示的"剩余 9 积分"是**已兑换到实例池**的余额
- 实际持有 **400 开发者积分**，**每天可兑 20 小时**，可持续 **20 天**
- **额度不是瓶颈，你的时间和注意力才是**

因此策略从"省积分"改为"**每开一次机就产出一个可交付结果**"：

| 天 | 实验 | GPU 耗时 | 产出 |
|---|---|---|---|
| D1 | 难子集（参数≥3）评估 | 1 h | 93% 的真实含金量 |
| D1 | 规模对照 2000 条 | 2.1 h | 数据量-效果曲线左端点 |
| D2 | 规模对照 4000 条 | 4.3 h | 曲线中点（8156 已有） |
| D3 | 量化链闭合（merge→AWQ→评估） | 2 h | "训练4bit→部署4bit"精度损失 |
| D4 | 14B vs 32B 同任务对照 | 2 h | 成本-效果比 |
| D5+ | kernel 提速（dequant+GEMM / int4 WMMA） | 1–2 周 | 29.3→15 s/step，真正的差异化 |

**认证（ROCm Associate）并行做**：不占 GPU，值 500 ADP Points，也是简历条目。