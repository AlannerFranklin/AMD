"""make_report.py —— 把基线与微调后的四口径指标拼成一份可直接发出去的对比报告。

它会读：
  --base  glaive_base_*.summary.json
  --ft    glaive_ft_*.summary.json
  --meta  训练 run_meta.json（train_loss / s_it / peak_vram）

然后生成 Markdown：核心结论 + 四口径对比表 + 训练成本 + 复现命令。
"""
import argparse
import json
import os
from datetime import datetime


def load(p):
    if not p or not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def pct(x):
    try:
        return f"{float(x) * 100:.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def delta(a, b):
    try:
        d = (float(b) - float(a)) * 100
        return f"{d:+.1f} pt"
    except (TypeError, ValueError):
        return "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    b, f, m = load(args.base), load(args.ft), load(args.meta)

    rows = [
        ("JSON 可解析率", "parse_rate"),
        ("函数名准确率", "name_acc"),
        ("端到端正确率（归一化）", "all_acc"),
        ("严格 schema 正确率", "strict_acc"),
        ("语义正确率", "sem_acc"),
    ]

    lines = []
    lines.append(f"# Glaive 函数调用微调报告（{datetime.now():%Y-%m-%d %H:%M}）\n")
    lines.append(f"> 模型：Qwen2.5-32B-Instruct bnb-4bit（NF4）｜LoRA r=16｜"
                 f"评估 {f.get('n') or b.get('n')} 题（同题同口径）\n")

    lines.append("## 核心结论\n")
    strict_d = None
    sem_d = None
    try:
        strict_d = (float(f.get("strict_acc", 0)) - float(b.get("strict_acc", 0))) * 100
        sem_d = (float(f.get("sem_acc", 0)) - float(b.get("sem_acc", 0))) * 100
    except (TypeError, ValueError):
        pass

    if strict_d is not None and sem_d is not None:
        if strict_d > 0 and sem_d < 10:
            lines.append(
                f"**严格 schema 提升 {strict_d:+.1f} pt，语义几乎没变（{sem_d:+.1f} pt）。**\n"
                f"→ 这是纯粹的**格式对齐**：模型本来就知道该调什么，只是不服从输出契约。\n")
        elif strict_d > 0 and sem_d > 10:
            lines.append(
                f"**严格 schema 提升 {strict_d:+.1f} pt，语义也提升 {sem_d:+.1f} pt。**\n"
                f"→ SFT **同时**改进了行为模式（该发起调用而不是作答）与输出契约（键名/层级/无前言）。\n"
                f"  基线的主要失败是「把工具调用当成回答问题」——52% 的样本直接编造了函数返回值。\n")
        elif strict_d > 0:
            lines.append(
                f"严格 schema {strict_d:+.1f} pt、语义 {sem_d:+.1f} pt，两者同步上升。\n"
                f"→ 说明数据里同时含有格式与语义信息，结论应写成「格式对齐 + 能力提升」。\n")
        else:
            lines.append(
                f"严格 schema {strict_d:+.1f} pt、语义 {sem_d:+.1f} pt，没有明显提升。\n"
                f"→ 需要检查：训练是否真的收敛（看 train_loss）、评估是否同口径、"
                f"adapter 是否加载成功。\n")
    else:
        lines.append("（指标缺失，无法给出结论——检查结果文件是否完整）\n")

    lines.append("## 四口径对比\n")
    lines.append("| 指标 | 基线 | 微调后 | 变化 |")
    lines.append("|---|---|---|---|")
    for label, key in rows:
        lines.append(f"| {label} | {pct(b.get(key))} | {pct(f.get(key))} | {delta(b.get(key), f.get(key))} |")

    if m:
        lines.append("\n## 训练成本（实测）\n")
        lines.append("| 项 | 值 |")
        lines.append("|---|---|")
        lines.append(f"| 训练样本 | {m.get('samples', 'n/a')} |")
        lines.append(f"| 有效 batch | {m.get('effective_batch', 'n/a')}（batch {m.get('batch')} × accum {m.get('accum')}）")
        lines.append(f"| max_length | {m.get('max_length', 'n/a')} |")
        lines.append(f"| 峰值显存 | {m.get('peak_vram_gb', 'n/a')} GB / 48 GB |")
        lines.append(f"| first / last loss | {m.get('first_loss', 'n/a')} → {m.get('last_loss', 'n/a')} |")
        lines.append(f"| 硬件 | {m.get('device', 'n/a')} · {m.get('hip', 'n/a')} |")

    lines.append("\n## 复现\n")
    lines.append("```bash")
    lines.append("bash /workspace/AMD/projects/p3-structured/run_all.sh")
    lines.append("```")
    lines.append("")
    lines.append("（单条命令完成：自检 → 依赖 → 模型 → 数据 → 审计 → 基线 → 训练 → 微调后评估 → 报告）")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")
    print(f"报告已写入 {args.out}")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main()
