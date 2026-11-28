"""make_smoke_data.py —— 生成一份极小的本地数据，专门用来"验证 pipeline"。

为什么需要它：冒烟测试要验证的是 **代码路径能不能跑**（4bit 加载 + LoRA 挂载 +
chat template + trainer），跟数据从哪来毫无关系。用真实数据集冒烟有个风险：
数据集还没下完、或者 HF 不通，你就分不清"是环境坏了"还是"是网络坏了"。

用法：
    python make_smoke_data.py --out /workspace/data/smoke.jsonl --n 200

注意：这份数据**只用来验证能跑**，绝不能用来训练正式模型，也不要用它评估效果。
"""
import argparse
import json
import os

TEMPLATES = [
    ("把下面这句话改写成更正式的表达：{x}",
     "正式表述：{x}。"),
    ("用一句话解释什么是 {x}。",
     "{x} 是一种常见的技术概念，通常指在特定场景下为达成目标而采用的一套方法。"),
    ("我有一段代码报错，可能的原因是什么？问题描述：{x}",
     "先看三点：一是输入数据的形状是否与模型期望一致；二是数据类型是否匹配；"
     "三是边界条件（空输入、超长序列）是否处理。建议加最小复现来定位。"),
    ("请把这句话翻译成英文：{x}",
     "English: This is a translated sentence about {x}."),
    ("总结这段话的要点：{x}",
     "要点：一是核心结论，二是适用范围，三是需要注意的边界条件。"),
]

FILLERS = [
    "梯度累积", "显存碎片", "批处理大小", "学习率预热", "量化误差",
    "上下文长度", "注意力掩码", "数据并行", "算子融合", "访存带宽",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/workspace/data/smoke.jsonl")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i in range(args.n):
            q, a = TEMPLATES[i % len(TEMPLATES)]
            x = FILLERS[i % len(FILLERS)]
            f.write(json.dumps({
                "messages": [
                    {"role": "user", "content": q.format(x=x)},
                    {"role": "assistant", "content": a.format(x=x) + f"（样本 {i}）"},
                ]
            }, ensure_ascii=False) + "\n")
    print(f"已写入 {args.out}：{args.n} 条")
    print("只用于验证 pipeline，不要用于正式训练或效果评估。")


if __name__ == "__main__":
    main()
