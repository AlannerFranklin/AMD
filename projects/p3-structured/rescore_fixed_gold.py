"""rescore_fixed_gold.py —— 用修正后的 gold 重新给"已有输出"打分（不需要 GPU、不需要重训）。

背景（2026-11-29）：prepare 阶段的 parse_call 有个 bug——当 arguments 用单引号包住、
且内层参数里也有 "name" 字段时，会把内层参数对象误判为调用，产出错误的 gold，例如：

    真实调用  {"name": "create_user_profile", "arguments": '{"name": "John", "age": 25}'}
    错误 gold {"name": "John", "arguments": {}}

模型其实答对了，却被判错。修好 parser 后，用新数据重新给旧输出打分即可
得到真实准确率，无需重训。

用法：
    python rescore_fixed_gold.py \
        --old-test  /workspace/data/glaive_test.jsonl \
        --results   /workspace/results/glaive_ft_906.jsonl \
        --new-test  /workspace/data_v2/glaive_test.jsonl \
        --out       /workspace/results/rescore_ft_906.json

匹配方式：用「用户消息原文」作为键（gold 修正不改变用户消息），因此新旧可对齐。
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_glaive import extract_json, normalize_call  # noqa: E402


def first_user(row):
    for m in row["messages"]:
        if m["role"] == "user":
            return m["content"].strip()
    return ""


def gold_of(row):
    try:
        return json.loads(row["messages"][-1]["content"])
    except Exception:
        return None


def same(a, b):
    """严格的参数相等：类型与值都要一致。"""
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-test", default="/workspace/data/glaive_test.jsonl")
    ap.add_argument("--results", default="/workspace/results/glaive_ft_906.jsonl")
    ap.add_argument("--new-test", default="/workspace/data_v2/glaive_test.jsonl")
    ap.add_argument("--out", default="/workspace/results/rescore_ft_906.json")
    ap.add_argument("--show", type=int, default=8, help="最多展示多少条被改判的样本")
    ap.add_argument("--align", choices=["index", "prompt"], default="index",
                    help=("对齐方式。index=按行号（推荐：新旧数据由同一脚本按同一顺序生成）；"
                          "prompt=按第一条用户消息（不安全：Glaive 里同一句用户请求大量重复，会撞库）"))
    ap.add_argument("--diagnose", action="store_true", help="只打印对齐诊断，不改分")
    args = ap.parse_args()

    old = [json.loads(l) for l in open(args.old_test, encoding="utf-8") if l.strip()]
    res = {}
    for l in open(args.results, encoding="utf-8"):
        try:
            r = json.loads(l)
            res[r["i"]] = r
        except Exception:
            continue

    new_rows = [json.loads(l) for l in open(args.new_test, encoding="utf-8") if l.strip()]

    # 对齐诊断：同一句用户请求在 Glaive 里大量重复，用 prompt 当键会撞库
    prompts = [first_user(r) for r in old]
    uniq = len(set(prompts))
    print(f"[对齐] old={len(old)} new={len(new_rows)} 唯一用户消息={uniq}")
    if uniq < len(prompts):
        print(f"[对齐] 注意：有 {len(prompts)-uniq} 条用户消息重复，因此 prompt 匹配不安全")

    # 行号对齐校验：逐行比较用户消息是否一致
    idx_ok = min(len(old), len(new_rows))
    idx_mismatch = sum(1 for i in range(idx_ok) if first_user(old[i]) != first_user(new_rows[i]))
    print(f"[对齐] 行号对齐下用户消息不一致的条数：{idx_mismatch} / {idx_ok}")
    if args.diagnose:
        print("[诊断] 结束（未改分）")
        return

    if args.align == "index":
        if idx_mismatch > idx_ok * 0.02:
            print(f"[对齐] 行号对齐不可信（{idx_mismatch} 条不一致），退回 prompt 匹配")
            new_by_prompt = {first_user(r): r for r in new_rows}
            use_index = False
        else:
            print("[对齐] 行号对齐可信，按 index 一一对应")
            use_index = True
    else:
        new_by_prompt = {first_user(r): r for r in new_rows}
        use_index = False

    n = matched = 0
    old_ok = new_ok = 0
    changed_gold = 0
    flips = []          # 由错改对 / 由对改错
    unmatched = 0

    for i, row in enumerate(old):
        r = res.get(i)
        if r is None:
            continue
        n += 1
        g_old = gold_of(row)
        if use_index:
            new_row = new_rows[i] if i < len(new_rows) else None
        else:
            new_row = new_by_prompt.get(first_user(row))
        if new_row is None:
            unmatched += 1
            continue
        matched += 1
        g_new = gold_of(new_row)
        if g_new is None:
            continue

        if g_old != g_new:
            changed_gold += 1

        gen = r.get("gen", "")
        pred, _ = normalize_call(extract_json(gen))
        ok_old = (isinstance(g_old, dict) and pred is not None
                  and pred.get("name") == g_old.get("name")
                  and same(pred.get("arguments"), g_old.get("arguments")))
        ok_new = (pred is not None
                  and pred.get("name") == g_new.get("name")
                  and same(pred.get("arguments"), g_new.get("arguments")))

        old_ok += ok_old
        new_ok += ok_new
        if ok_old != ok_new:
            flips.append({"i": i, "old_ok": ok_old, "new_ok": ok_new,
                          "gold_old": g_old, "gold_new": g_new, "pred": pred,
                          "user": first_user(row)[:160]})

    print(f"旧测试集 {len(old)} 条，有结果 {n} 条，按用户消息匹配上新数据 {matched} 条（未匹配 {unmatched}）")
    print(f"gold 被修正的条数：{changed_gold}")
    print()
    print(f"旧口径严格准确率：{old_ok/max(matched,1):.4f}  ({old_ok}/{matched})")
    print(f"新口径严格准确率：{new_ok/max(matched,1):.4f}  ({new_ok}/{matched})")
    print(f"变化：{(new_ok-old_ok)/max(matched,1)*100:+.2f} pt")
    print()
    print(f"改判 {len(flips)} 条（其中由错改对 {sum(1 for f in flips if f['new_ok'])}，"
          f"由对改错 {sum(1 for f in flips if not f['new_ok'])}）")
    for f in flips[:args.show]:
        print("-" * 60)
        print(f"[{f['i']}] {'错→对' if f['new_ok'] else '对→错'}")
        print("  USER    :", f["user"].replace("\n", " "))
        print("  GOLD_old:", json.dumps(f["gold_old"], ensure_ascii=False)[:200])
        print("  GOLD_new:", json.dumps(f["gold_new"], ensure_ascii=False)[:200])
        print("  PRED    :", json.dumps(f["pred"], ensure_ascii=False)[:200])

    summary = {"n": n, "matched": matched, "unmatched": unmatched,
               "changed_gold": changed_gold,
               "acc_old": old_ok / max(matched, 1), "acc_new": new_ok / max(matched, 1),
               "flips": len(flips)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump({"summary": summary, "details": flips}, fp, ensure_ascii=False, indent=2)
    print()
    print(f"已写入 {args.out}")


if __name__ == "__main__":
    main()
