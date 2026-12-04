"""rescore_tolerant.py —— 用"约定宽容"的口径重算已有评估结果（不需要 GPU）。

动机（2026-12-04 实验）：严格字典相等会低估真实能力，因为**测试集 gold 本身约定不一致**：

    translate_text: 有的 gold 写 "French"/"English"，有的写 "fr"/"en"
    find_restaurants: 有的 gold 不给 price_range，有的给

于是无论训练数据选哪种约定，严格口径下都会"修一半坏一半"。

本工具把 gold 与 pred **同时**归一后比较：
  1. 枚举归一：语言/货币的长名字 ↔ 短代码统一到规范形式
  2. 数值等价：2.0 == 2
  3. 忽略空值多余字段：pred 多出来的字段若值为 {} / [] / None / "" 则不算错
  4. 字符串大小写/首尾空白不敏感

用法：
    python tools/rescore_tolerant.py \
        --results /workspace/results/v2_clean_906.jsonl \
        --out /workspace/results/tolerant_clean_906.json
"""
import argparse
import json
import os
from collections import Counter

LANG = {
    "english": "en", "french": "fr", "german": "de", "spanish": "es", "italian": "it",
    "portuguese": "pt", "russian": "ru", "japanese": "ja", "korean": "ko",
    "chinese": "zh", "chinese (simplified)": "zh", "chinese (traditional)": "zh-tw",
    "arabic": "ar", "hindi": "hi", "dutch": "nl", "turkish": "tr", "vietnamese": "vi",
    "thai": "th", "polish": "pl", "swedish": "sv", "indonesian": "id",
}
CURRENCY = {
    "us dollar": "USD", "dollar": "USD", "dollars": "USD", "euro": "EUR", "euros": "EUR",
    "pound": "GBP", "pounds": "GBP", "yen": "JPY", "yuan": "CNY", "rmb": "CNY",
    "rupee": "INR", "won": "KRW", "franc": "CHF",
}
LANG_KEYS = {"source_language", "target_language", "language", "source_lang", "target_lang",
             "from_language", "to_language"}
CUR_KEYS = {"from_currency", "to_currency", "currency", "source_currency", "target_currency"}
EMPTY = ({}, [], None, "")


def canon(key, v):
    if isinstance(v, str):
        s = v.strip()
        low = s.lower()
        if key in LANG_KEYS and low in LANG:
            return LANG[low]
        if key in CUR_KEYS and low in CURRENCY:
            return CURRENCY[low]
        if key in LANG_KEYS and len(s) <= 5 and "-" not in s:
            return s.lower()
        if key in CUR_KEYS and len(s) == 3 and s.isalpha():
            return s.upper()
        return s
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, dict):
        return {k: canon(k, x) for k, x in v.items()}
    if isinstance(v, list):
        return [canon(key, x) if isinstance(x, dict) is False else canon("", x) for x in v]
    return v


def args_equal(gold_args, pred_args):
    if not isinstance(pred_args, dict):
        return False
    g = {k: canon(k, v) for k, v in (gold_args or {}).items()}
    p_raw = pred_args or {}
    # 忽略 pred 里"空值"的多余字段
    p = {k: canon(k, v) for k, v in p_raw.items()
         if not (k not in g and v in EMPTY)}
    if set(g) != set(p):
        return False
    return all(g[k] == p[k] for k in g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="/workspace/results/tolerant_rescore.json")
    args = ap.parse_args()

    all_out = {}
    for path in args.results:
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        if not rows:
            print(f"[skip] {path} 为空")
            continue
        strict = sum(1 for r in rows if r.get("strict_ok"))
        parse = sum(1 for r in rows if r.get("parse"))
        tol = 0
        kinds = Counter()
        for r in rows:
            gold = r.get("gold") or {}
            pred = r.get("pred")
            ok = (pred is not None
                  and pred.get("name") == gold.get("name")
                  and args_equal(gold.get("arguments"), pred.get("arguments")))
            tol += bool(ok)
            if not ok:
                kinds[r.get("kind", "?")] += 1
        n = len(rows)
        name = os.path.basename(path)
        all_out[name] = {"n": n, "parse": parse / n, "strict": strict / n, "tolerant": tol / n}
        print(f"{name:<34} n={n:<4} 解析 {parse/n:.4f}  严格 {strict/n:.4f}  **宽容 {tol/n:.4f}**"
              f"  (+{100*(tol-strict)/n:.1f} pt)")

    with open(args.out, "w", encoding="utf-8") as fp:
        json.dump(all_out, fp, ensure_ascii=False, indent=2)
    print(f"\n已写入 {args.out}")


if __name__ == "__main__":
    main()
