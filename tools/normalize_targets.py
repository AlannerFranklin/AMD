"""normalize_targets.py —— 修数据内容（不是调权重）。

背景（2026-12-03 实验）：对高频失败函数做过采样 3 倍，200 题准确率**一点没变**（0.9350 → 0.9350）。
诊断结论：错误不是"见得太少"，而是**训练数据本身的规范问题**：

  1. 缺字段：schema 声明了 `size`，但训练样本的 target 不写 —— 模型学会了"少写字段"
  2. 枚举不一致：同一字段有时写 `"French"`，有时写 `"fr"`，而测试集 gold 只要短代码
  3. target 里没有 JSON 的样本（我们已在 prep 里剔除）

这个脚本对**已生成的训练集**做三件事，并给出明确统计：

  规则 A（枚举归一）：把语言/货币/单位的长名字替换成短代码
  规则 B（字段补齐）：target 缺少 schema 声明的字段时，尝试从用户文本里抽取；
                     抽不到就**丢弃这条**（宁可少一条，也不要教模型写残缺）
  规则 C（去重）：完全重复的去掉

用法：
    python tools/normalize_targets.py \
        --train /workspace/data_v2/glaive_train.jsonl \
        --out   /workspace/data_v2/glaive_train_norm.jsonl \
        --report /workspace/results/normalize_report.json
"""
import argparse
import json
import re
from collections import Counter

# ---------- 规则 A：枚举归一 ----------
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


def normalize_value(key, value):
    if not isinstance(value, str):
        return value
    v = value.strip()
    low = v.lower()
    if key in LANG_KEYS and low in LANG:
        return LANG[low]
    if key in CUR_KEYS and low in CURRENCY:
        return CURRENCY[low]
    # 已经是 2-3 字母代码就不动
    if key in LANG_KEYS and re.fullmatch(r"[a-zA-Z]{2,3}(-[a-zA-Z]{2,4})?", v):
        return v.lower() if "-" not in v else v
    if key in CUR_KEYS and re.fullmatch(r"[A-Z]{3}", v):
        return v
    return v


# ---------- 规则 B：字段补齐 ----------
def schema_props(row):
    """从 system 里抽取目标函数的 schema properties（可能是多个函数，按 name 匹配）。"""
    sysmsg = next((m["content"] for m in row["messages"] if m["role"] == "system"), "")
    try:
        target = json.loads(row["messages"][-1]["content"])
    except Exception:
        return None, None
    name = target.get("name")
    # 找出所有 {...} 里 name == 目标函数的对象
    dec = json.JSONDecoder()
    i = sysmsg.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(sysmsg[i:])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and obj.get("name") == name:
            params = obj.get("parameters") or {}
            props = params.get("properties") or {}
            return target, (list(props.keys()) if isinstance(props, dict) else None)
        i = sysmsg.find("{", i + 1)
    return target, None


NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def try_fill(key, user_text, gold_args):
    """尝试从用户文本里为该字段找一个值；找不到返回 (False, None)。"""
    if key in gold_args:
        return True, gold_args[key]
    low = key.lower()
    if "date" in low or "birth" in low:
        m = DATE_RE.search(user_text)
        if m:
            return True, m.group(0)
    if any(t in low for t in ("size", "width", "height", "length", "count", "quantity", "amount",
                              "number", "age", "page")):
        m = NUM_RE.search(user_text)
        if m:
            return True, float(m.group(0)) if "." in m.group(0) else int(m.group(0))
    return False, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="/workspace/results/normalize_report.json")
    args = ap.parse_args()

    rows = []
    with open(args.train, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    stat = Counter()
    enum_fixed = Counter()
    field_filled = Counter()
    field_missing = Counter()
    seen = set()
    out_rows = []

    for row in rows:
        stat["in"] += 1
        target, props = schema_props(row)
        if target is None:
            stat["drop_bad_target"] += 1
            continue

        args_d = target.get("arguments") or {}
        if not isinstance(args_d, dict):
            stat["drop_bad_target"] += 1
            continue

        # 规则 A
        for k in list(args_d.keys()):
            before = args_d[k]
            after = normalize_value(k, before)
            if after != before:
                args_d[k] = after
                enum_fixed[k] += 1
                stat["enum_fixed"] += 1

        # 规则 B（仅当能拿到 schema）
        if props:
            user_text = " ".join(m["content"] for m in row["messages"] if m["role"] == "user")
            ok = True
            for p in props:
                if p in args_d:
                    continue
                got, val = try_fill(p, user_text, args_d)
                if got:
                    args_d[p] = val
                    field_filled[p] += 1
                    stat["field_filled"] += 1
                else:
                    field_missing[p] += 1
                    stat["field_missing"] += 1
                    ok = False
            if not ok:
                stat["drop_incomplete"] += 1
                continue

        target["arguments"] = args_d
        row["messages"][-1]["content"] = json.dumps(target, ensure_ascii=False)

        key = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True)
        if key in seen:
            stat["drop_duplicate"] += 1
            continue
        seen.add(key)
        out_rows.append(row)
        stat["out"] += 1

    with open(args.out, "w", encoding="utf-8") as g:
        for r in out_rows:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"输入 {stat['in']} 条 → 输出 {stat['out']} 条")
    for k in ("enum_fixed", "field_filled", "field_missing", "drop_incomplete",
              "drop_duplicate", "drop_bad_target"):
        print(f"  {k:<18} {stat[k]}")
    print("\n枚举被归一最多的字段：", dict(enum_fixed.most_common(6)))
    print("被补齐最多的字段：    ", dict(field_filled.most_common(6)))
    print("补不齐而丢弃的字段：  ", dict(field_missing.most_common(6)))
    print(f"\n预计训练步数（有效 batch 8）：{len(out_rows)//8}")

    with open(args.report, "w", encoding="utf-8") as fp:
        json.dump({"stat": dict(stat), "enum_fixed": dict(enum_fixed),
                   "field_filled": dict(field_filled),
                   "field_missing": dict(field_missing)},
                  fp, ensure_ascii=False, indent=2)
    print(f"报告：{args.report}")


if __name__ == "__main__":
    main()
