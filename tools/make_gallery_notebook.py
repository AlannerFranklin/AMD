"""make_gallery_notebook.py —— 生成提交到 AMD Radeon Cloud 模板库的 .ipynb。

产物：一个自包含、可跑通的教程 notebook：
  32B QLoRA 微调 + 函数调用严格格式评估（单卡 Radeon PRO W7900D 48 GB）

要求（模板库表单）：
  * .ipynb，≤900 KiB，输出清空
  * 别人点"启动"后能在 1 GPU 实例里按顺序跑通

用法：
    python tools/make_gallery_notebook.py --out E:/AMD-artifacts/templates/glaive_32b_qlora_radeon.ipynb
"""
import argparse
import json
import os


_IDS = {"n": 0}


def _next_id():
    _IDS["n"] += 1
    return f"cell-{_IDS['n']:02d}"


def md(text):
    return {"cell_type": "markdown", "id": _next_id(), "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "id": _next_id(), "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# 32B QLoRA 微调 + 函数调用严格格式评估（单卡 Radeon PRO W7900D 48 GB）

在**一张 48 GB 的 AMD Radeon 卡**上，把一个 32B 模型训练成"可靠输出严格函数调用 JSON"的模型。
全程只需要一张卡、约 8 小时；本 notebook 默认用 `MAX_STEPS=250` 演示版，约 2 小时跑完。

## 你会得到

| 指标（906 题留出集） | 微调前 | 微调后 |
|---|---|---|
| JSON 可解析率 | 77.0% | **98.6%** |
| 函数名准确率 | 14.0% | **98.6%** |
| **严格 schema 正确率**（键名列、层级、无前言） | **0.0%** | **93.7%** |

## 为什么这个问题值得做

未微调的 32B 模型**已经知道该调哪个函数、参数是什么**，但它不服从输出契约：

| base 模型的失败形态（100 题统计） | 占比 |
|---|---|
| 只输出参数、没有函数名 | 53% |
| 完全不给 JSON / 直接编造函数返回值 | 21% |
| 多包一层 `{"action": {...}}` | 17% |
| 键名写成 `function`/`parameters` | 8% |
| 严格正确 | 1% |

**这是"格式契约"问题，不是"能力"问题** —— 也正因为如此，几千条监督数据就能解决。

## 资源需求

| 项 | 值 |
|---|---|
| 显存 | 底座 17.9 GB + 训练峰值 **23.7 GB**（48 GB 卡余量充足） |
| 磁盘 | 模型 19 GB + 数据 1 GB |
| 时间 | 8156 条 1 epoch ≈ 8.3 小时（`MAX_STEPS=250` 演示版约 2 小时） |
| 建议实例 | 1 GPU · 16 核 · 55 GB · 自动销毁 1 天 |

## 实测成本（Radeon PRO W7900D 48 GB / ROCm 7.2.4 / PyTorch 2.10）

- 每步 **29.3 秒**（有效 batch 8），复现误差 <1%
- 吞吐 ≈ 70–83 token/s，≈ 14–16 TFLOPS（该卡峰值的 13–15%）
- **用 `BATCH=2` 可再快 29%**（29.6 → 20.9 秒/步，显存仅 +0.8 GB），见训练单元说明
"""),

    md("""
## 1. 环境自检

先确认三件事：torch 是 **ROCm 版**、能看到 GPU、磁盘够用。
"""),

    code(r'''
import os, shutil, subprocess, sys

def sh(cmd):
    print(f"$ {cmd}")
    print(subprocess.run(cmd, shell=True, text=True, capture_output=True).stdout.strip())

import torch
print("torch      ", torch.__version__)
print("hip        ", torch.version.hip)
print("gpu ready  ", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"device     {p.name} | gfx={getattr(p, 'gcnArchName', '?')} | {p.total_memory/1024**3:.1f} GB")
assert torch.version.hip is not None, "这不是 ROCm 版 torch，别 pip install torch，换镜像重开实例"
print()
sh("df -h /workspace | tail -1")
sh("free -g | head -2")
'''),

    md("""
## 2. 安装依赖（**不要** `pip install torch`）

镜像里已经预装 ROCm 版 torch；再装 torch 会把它换成 CUDA 版，整台机器就废了。
"""),

    code(r'''
!pip install -q --no-cache-dir modelscope peft accelerate datasets bitsandbytes trl
import importlib
for m in ("modelscope", "peft", "accelerate", "datasets", "bitsandbytes", "trl"):
    importlib.import_module(m)
print("依赖就绪")
'''),

    md("""
## 3. 下载 32B 4bit 底座（约 19 GB，5 分钟）

用 ModelScope 的**预量化 bnb-4bit** 权重：同样 32B，bf16 要 66 GB 显存放不下，
4bit 只要 19 GB。这是单卡跑 32B 的前提。
"""),

    code(r'''
import os
MODEL_DIR = "/workspace/models/Qwen2.5-32B-bnb4bit"
os.makedirs("/workspace/models", exist_ok=True)
if not os.path.isfile(f"{MODEL_DIR}/config.json"):
    !modelscope download --model unsloth/Qwen2.5-32B-Instruct-bnb-4bit --local_dir {MODEL_DIR}
print(subprocess.run(f"du -sh {MODEL_DIR}", shell=True, text=True, capture_output=True).stdout.strip())
'''),

    md("""
## 4. 准备数据：Glaive 函数调用（并修掉一个真实的坑）

这里有一处**必须注意的数据格式陷阱**，很多人第一次解析 Glaive 都会踩：

```
{"name": "create_user_profile", "arguments": '{"name": "John", "age": 25}'}
                                             ^                        ^
                                    arguments 的值用**单引号**包住内层 JSON
```

于是整个外层对象**不是合法 JSON**，`json.loads` 会失败。更隐蔽的是：
如果退化成"从每个 `{` 开始试解析"，**内层参数对象** `{"name": "John", "age": 25}`
本身也是合法 JSON、也有 `name` 字段，就会被误判成"函数调用"，
产出错误标签 `{"name": "John", "arguments": {}}` —— 而且**评估指标几乎察觉不到**，
因为评分用的也是这份错误标签。

下面这份解析器做了两件事：先按标准 JSON 解析；失败则用正则抓 `name`/`arguments`，
并**要求候选对象必须同时含 `arguments` 键**，从根上排除内层对象。
"""),

    code(r'''
import ast, json, random, re
from datasets import load_dataset

FC_TAG = "<functioncall>"
FCALL_RE = re.compile(r'"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(.+?)\s*\}\s*(?:<\|endoftext\|>|$)', re.S)

def _norm_args(raw):
    raw = (raw or "").strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        raw = raw[1:-1].strip()
    if not raw:
        return {}
    try:
        v = json.loads(raw)
    except json.JSONDecodeError:
        try:
            v = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None
    return v if isinstance(v, dict) else None

def parse_call(text):
    pos = text.find(FC_TAG)
    if pos == -1:
        return None
    dec = json.JSONDecoder()
    idx = text.find("{", pos)
    while idx != -1:
        try:
            obj, _ = dec.raw_decode(text[idx:])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            if "arguments" not in obj:          # ← 关键守卫：排除内层参数对象
                idx = text.find("{", idx + 1); continue
            nm = obj.get("name")
            if isinstance(nm, str) and nm.strip() and " " not in nm.strip():
                args = obj.get("arguments")
                args = _norm_args(args) if isinstance(args, str) else (args or {})
                if isinstance(args, dict):
                    return {"name": nm.strip(), "arguments": args}
        idx = text.find("{", idx + 1)
    m = FCALL_RE.search(text[pos:])
    if not m or " " in m.group(1).strip():
        return None
    args = _norm_args(m.group(2))
    return {"name": m.group(1).strip(), "arguments": args} if args is not None else None

SEG = re.compile(r"\n\n\n(?=USER:|ASSISTANT:|FUNCTION RESPONSE:)")
def segments(chat):
    parts = [p.strip() for p in SEG.split(chat.strip()) if p.strip()]
    out = []
    for i in range(len(parts) - 1):
        role = parts[i].split(":", 1)[0].strip().upper()
        text = ":".join(parts[i].split(":")[1:]).replace("<|endoftext|>", "").strip()
        out.append((role.lower(), text))
    return out

def to_sample(row):
    msgs = [{"role": "system", "content": row.get("system", "")}]
    turn_calls = []
    for role, text in segments(row["chat"]):
        if role == "function response":
            continue
        msgs.append({"role": "user" if role == "user" else "assistant", "content": text})
        if role == "assistant":
            c = parse_call(text)
            if c:
                turn_calls.append(c)
    if not turn_calls:
        return None
    last = turn_calls[-1]
    msgs = [m for m in msgs if m["role"] in ("system", "user", "assistant")]
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    if not msgs:
        return None
    msgs[-1] = {"role": "assistant", "content": json.dumps(last, ensure_ascii=False)}
    return msgs, last

raw = load_dataset("glaiveai/glaive-function-calling-v2", split="train")
LIMIT = 20000
kept, samples = 0, []
for i, row in enumerate(raw):
    if i >= LIMIT:
        break
    got = to_sample(row)
    if got is None:
        continue
    msgs, target = got
    h = abs(hash(json.dumps(msgs, ensure_ascii=False))) % 100
    samples.append({"messages": msgs, "_split": "test" if h < 10 else "train"})
    kept += 1

train = [s for s in samples if s["_split"] == "train"]
test = [s for s in samples if s["_split"] == "test"]
os.makedirs("/workspace/data", exist_ok=True)
for name, data in (("train", train), ("test", test)):
    with open(f"/workspace/data/glaive_{name}.jsonl", "w", encoding="utf-8") as f:
        for s in data:
            f.write(json.dumps({"messages": s["messages"]}, ensure_ascii=False) + "\n")
print(f"保留 {kept} 条 → train {len(train)} / test {len(test)}（保留率 {kept/LIMIT:.1%}）")
'''),

    md("""
## 5. 训练前先审计数据（这一步能省掉几小时白干）

**教训**：不要直接开训。先确认三件事 —— 输出形态是否统一、答案是否够长（够长才有信息量）、
指令是否集中在同一个任务上。数据混了任务，训完的结论无法解释。
"""),

    code(r'''
from collections import Counter
rows = [json.loads(l) for l in open("/workspace/data/glaive_train.jsonl", encoding="utf-8")]
kinds, lens = Counter(), []
for r in rows:
    c = r["messages"][-1]["content"]
    lens.append(len(c))
    try:
        o = json.loads(c)
        kinds["JSON 对象"] += 1
        kinds["函数调用"] += 1 if ("name" in o and "arguments" in o) else 0
    except Exception:
        kinds["非 JSON"] += 1
lens.sort()
print(f"样本数 {len(rows)}")
print(f"输出形态 {dict(kinds)}")
print(f"答案长度 中位数 {lens[len(lens)//2]} 字符，P90 {lens[int(len(lens)*0.9)]}")
print()
ok_shape = kinds["函数调用"] / len(rows) > 0.95
ok_len = lens[len(lens)//2] > 50
print(f"审计：形态统一={ok_shape}  答案够长={ok_len}  →", "通过" if ok_shape and ok_len else "建议先修数据")
'''),

    md("""
## 6. 基线评估（**先测再训**）

如果基线已经在 95%+，微调没有空间；先测基线，才知道值不值得训。
这里用四个口径，避免"总分掩盖问题"：

- **JSON 可解析率**：会不会吐 JSON
- **函数名准确率**：选对函数没有
- **严格 schema 正确率**：键名/层级/无前言 全对（**主指标**）
- **语义正确率**：参数对就算对，不管格式
"""),

    code(r'''
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch, time

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
base = AutoModelForCausalLM.from_pretrained(MODEL_DIR, device_map="auto")
base.eval()

def extract_json(text):
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            o, _ = dec.raw_decode(text[i:])
            if isinstance(o, dict):
                return o
        except json.JSONDecodeError:
            pass
        i = text.find("{", i + 1)
    return None

def generate(model, msgs, max_new_tokens=96):
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

def evaluate(model, n=50):
    rows = [json.loads(l) for l in open("/workspace/data/glaive_test.jsonl", encoding="utf-8")][:n]
    ok_parse = ok_name = ok_strict = ok_sem = 0
    t0 = time.time()
    for r in rows:
        gold = json.loads(r["messages"][-1]["content"])
        gen = generate(model, r["messages"][:-1])
        pred = extract_json(gen)
        ok_parse += pred is not None
        name_ok = bool(pred) and pred.get("name") == gold.get("name")
        ok_name += name_ok
        args_ok = bool(pred) and pred.get("arguments") == gold.get("arguments")
        ok_sem += args_ok and (pred.get("name") in (None, gold.get("name")))
        ok_strict += name_ok and args_ok and set(pred) == {"name", "arguments"}
    k = len(rows)
    print(f"n={k}  解析 {ok_parse/k:.3f}  函数名 {ok_name/k:.3f}  严格 {ok_strict/k:.3f}  语义 {ok_sem/k:.3f}"
          f"  ({time.time()-t0:.0f}s)")
    return ok_strict / k

baseline = evaluate(base, n=30)
'''),

    md("""
## 7. QLoRA 训练

关键参数与理由：

| 参数 | 值 | 为什么 |
|---|---|---|
| LoRA r / alpha | 16 / 32 | 7 个线性层全覆盖，可训练参数仅 **0.408%**（1.34 亿） |
| 有效 batch | 8 | `BATCH=2, GRAD_ACCUM=4` 比 `1×8` **快约 29%**，显存只多 0.8 GB |
| max_length | 1024 | 数据 token 中位数仅 228、最长 591，**加长无收益** |
| lr | 2e-4（cosine） | QLoRA 常用值 |
| epoch | 1 | 8156 条 1 轮已到 0.09 loss，多轮会过拟合格式 |

演示版用 `MAX_STEPS=250`（约 2 小时）；想跑满 1 epoch 就设 `MAX_STEPS=-1`。
"""),

    code(r'''
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

MAX_STEPS = 250        # -1 = 完整 1 epoch（约 8.3 小时）
BATCH, GRAD_ACCUM = 2, 4

ds = load_dataset("json", data_files="/workspace/data/glaive_train.jsonl", split="train")

def to_text(example):
    return {"text": tok.apply_chat_template(example["messages"], tokenize=False)}
ds = ds.map(to_text, remove_columns=ds.column_names)

args = SFTConfig(
    output_dir="/workspace/out/glaive-lora",
    per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    max_steps=MAX_STEPS,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=10,
    save_strategy="no",
    max_length=1024,
    gradient_checkpointing=True,
    bf16=True,
    report_to="none",
)
trainer = SFTTrainer(
    model=base,
    args=args,
    train_dataset=ds,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                           task_type="CAUSAL_LM",
                           target_modules=["q_proj","k_proj","v_proj","o_proj",
                                           "gate_proj","up_proj","down_proj"]),
)
trainer.train()
trainer.save_model("/workspace/out/glaive-lora")
print("adapter 保存在 /workspace/out/glaive-lora")
print(f"峰值显存 {torch.cuda.max_memory_allocated()/1024**3:.2f} GB")
'''),

    md("""
## 8. 微调后评估 + 对比

同一个 `evaluate()`，同一个测试集，才能对比。
"""),

    code(r'''
from peft import PeftModel
ft = PeftModel.from_pretrained(base, "/workspace/out/glaive-lora")
ft.eval()

print("微调前：", end="")
before = evaluate(base, n=30)
print("微调后：", end="")
after = evaluate(ft, n=30)
print(f"\n严格 schema 正确率：{before:.3f} → {after:.3f}（{after-before:+.3f}）")
'''),

    md("""
## 9. 部署：两种方式

| 方式 | 需要 | 适合 |
|---|---|---|
| **运行时加载 adapter** | 底座 19 GB + adapter 257 MB | 灵活，多个 adapter 共存 |
| **合并成完整模型** | 一次 merge，产出 19 GB（4bit）/ 66 GB（bf16） | 部署简单 |

注意：**32B 在这台 55 GB 内存的机器上无法 merge 成 bf16**（需要 64 GB+）。
要 merge 就换 14B；或者用 vLLM 直接加载 adapter 做服务。
"""),

    code(r'''
# 推理示例：加载 adapter 生成严格 JSON 调用
msgs = [
    {"role": "system", "content": 'You are a helpful assistant with access to the following functions. Use them if required - {"name": "get_news_headlines", "description": "Get news", "parameters": {"type": "object", "properties": {"country": {"type": "string"}}}}'},
    {"role": "user", "content": "What's the news in China?"},
]
print(generate(ft, msgs))
# 期望输出形如：{"name": "get_news_headlines", "arguments": {"country": "China"}}
'''),

    md("""
## 10. 我们在做的过程中踩到的 5 个坑（这些比代码更值钱）

1. **`kill -9` 会弄坏 GPU**：中断训练请用 `Ctrl-C`。我们有一次强杀之后，
   任何 `.to("cuda")` 都会挂住，只能重开实例。
2. **后台任务不要写 pty**：脚本里用 `exec > >(tee -a log)` 时，关掉浏览器页面后
   `tee` 会被 SIGTTOU 挂起 → 管道写满 → python 的 `print` 永久阻塞。
   **改成 `exec >> "$log"` 直接追加文件**。
3. **Glaive 的 `arguments` 是单引号包内层 JSON**，且内层可能含 `name` 字段 —— 见第 4 节。
   解析器必须要求候选对象含 `arguments` 键，否则会静默产出错误标签。
4. **不要给 `/workspace` 建 swapfile**：容器里 `swapon` 会 `Operation not permitted`，
   而文件本身会把 98 GiB 的临时盘撑爆，导致实例被回收。
5. **评估超时要给足**：906 题在这张卡上约 2 小时。写死 90 分钟会**静默截断**，
   得到一个假的准确率。

## 11. 复现与延伸

- 完整代码、脚本、报告：https://github.com/AlannerFranklin/AMD
- 模型权重（adapter）：https://www.modelscope.ai/models/alannerfranklin/glaive-lora-qwen25-32b
- 下一步可以试：把数据量从 2k → 4k → 8k 做曲线；给测试集加干扰函数测"选函数"能力；
  用 vLLM 测真实部署吞吐（`transformers.generate` 的数字偏低）。

> 实测结果（906 题留出集）：**严格 schema 正确率 0.0% → 93.7%**，
> 训练 8 小时 18 分，峰值显存 23.7 GB，单卡 Radeon PRO W7900D。
"""),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="E:/AMD-artifacts/templates/glaive_32b_qlora_radeon.ipynb")
    args = ap.parse_args()
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    size = os.path.getsize(args.out)
    print(f"已生成 {args.out}")
    print(f"大小 {size/1024:.1f} KiB（上限 900 KiB）—— {'OK' if size < 900*1024 else '太大，需要精简'}")
    print(f"单元数 {len(CELLS)}（markdown {sum(1 for c in CELLS if c['cell_type']=='markdown')} / code {sum(1 for c in CELLS if c['cell_type']=='code')}）")


if __name__ == "__main__":
    main()
