"""error_analysis.py —— 把剩余错误按类型拆开，产出"该补什么数据"的清单。

输入：eval_glaive.py 产出的逐题结果（含 gold / pred / gen）
输出：错误分类统计 + 每类示例 + 最容易错的函数/参数名

用法：
    python tools/error_analysis.py \
        --results /workspace/results/v2_clean_906.jsonl \
        --data    /workspace/data_v2/glaive_test.jsonl \
        --out     /workspace/results/error_analysis.json --show 3
"""
import argparse
import json
from collections import Counter


def classify(gold, pred, gen):
    """返回 (大类, 细类)"""
    if pred is None:
        return "无JSON", "解析失败/纯文字"
    gn, pa = gold.get("name"), pred.get("name")
    if pa != gn:
        return "选错函数", f"gold={gn} pred={pa}"
    ga = gold.get("arguments") or {}
    aa = pred.get("arguments") or {}
    if not isinstance(aa, dict):
        return "参数结构错", "pred.arguments 不是对象"
    gk, ak = set(ga), set(aa)
    if gk - ak and ak - gk:
        return "参数键错", "缺失+多余"
    if gk - ak:
        return "参数键错", "缺失字段"
    if ak - gk:
        return "参数键错", "多余字段"
    # 键一致，看值
    diffs = [k for k in gk if ga[k] != aa[k]]
    if not diffs:
        return "其他", "键值全对但被判错"
    kinds = set()
    for k in diffs:
        g, a = ga[k], aa[k]
        if type(g) is not type(a):
            kinds.add(f"类型:{type(g).__name__}→{type(a).__name__}")
        elif isinstance(g, (int, float)) and isinstance(a, (int, float)):
            kinds.add("数值偏差")
        elif isinstance(g, list):
            kinds.add("数组内容不同")
        elif isinstance(g, dict):
            kinds.add("嵌套对象不同")
        else:
            kinds.add("字符串不同")
    return "参数值错", "+".join(sorted(kinds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="/workspace/results/error_analysis.json")
    ap.add_argument("--show", type=int, default=3, help="每类展示几个例子")
    args = ap.parse_args()

    test = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    rows = []
    for l in open(args.results, encoding="utf-8"):
        try:
            rows.append(json.loads(l))
        except Exception:
            continue

    coarse = Counter()
    fine = Counter()
    fn_counter = Counter()
    examples = {}
    n_err = 0

    for r in rows:
        if r.get("strict_ok"):
            continue
        n_err += 1
        gold = r.get("gold") or {}
        pred = r.get("pred")
        c, f = classify(gold, pred, r.get("gen", ""))
        coarse[c] += 1
        fine[f] += 1
        fn_counter[gold.get("name", "?")] += 1
        examples.setdefault(c, []).append({
            "i": r.get("i"),
            "gold": gold, "pred": pred,
            "gen": (r.get("gen") or "")[:200],
        })

    total = len(rows)
    print(f"总样本 {total}，错误 {n_err}（{n_err/max(total,1):.2%}）\n")
    print("=== 错误大类 ===")
    for c, v in coarse.most_common():
        print(f"  {c:<10} {v:>4}  ({v/max(n_err,1):.1%})")
    print("\n=== 错误细类 ===")
    for f, v in fine.most_common(12):
        print(f"  {f:<32} {v:>4}")
    print("\n=== 最容易错的函数（gold 侧）===")
    for fn, v in fn_counter.most_common(10):
        print(f"  {fn:<28} {v:>3}")

    for c, exs in examples.items():
        print(f"\n--- 示例：{c} ---")
        for e in exs[:args.show]:
            print(f"  [{e['i']}] GOLD {json.dumps(e['gold'], ensure_ascii=False)[:150]}")
            print(f"        PRED {json.dumps(e['pred'], ensure_ascii=False)[:150]}")

    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump({
            "total": total, "errors": n_err,
            "coarse": dict(coarse), "fine": dict(fine),
            "top_functions": dict(fn_counter.most_common(20)),
            "examples": examples,
        }, fp, ensure_ascii=False, indent=2)
    print(f"\n已写入 {args.out}")


if __name__ == "__main__":
    main()
