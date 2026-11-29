"""eval_glaive.py —— 函数调用（结构化抽取）评估：函数名 + 参数 JSON 精确匹配。

指标（三个层次，避免"看起来很准"）：
  1. **JSON 可解析率**：模型输出能不能抽出一个 JSON 对象（格式能力）
  2. **函数名准确率**：抽对函数
  3. **参数完全匹配率**：name 与 arguments 全对（这才算端到端正确）

参数比较是**严格字典相等**（键集合与值都要一致，字符串去首尾空白，数字按数值比）。
宽松匹配会掩盖问题，所以默认不放宽；可用 --lenient 只在参数是超集时算对。

用法：
    python eval_glaive.py --model /workspace/models/Qwen2.5-32B-bnb4bit \
        --data /workspace/data/glaive_test.jsonl --limit 100 \
        --out /workspace/results/glaive_base.jsonl
    # 微调后加 --adapter
"""
import argparse
import json
import os
import re

import torch

OBJ_RE = re.compile(r"\{.*\}", re.S)


def extract_json(text):
    """从生成文本里抓第一个 JSON 对象（容忍前后废话）。"""
    if not text:
        return None
    # 先试整体
    t = text.strip()
    try:
        return json.loads(t)
    except Exception:
        pass
    # 再去掉代码围栏
    t2 = re.sub(r"```(?:json)?", "", t).strip()
    try:
        return json.loads(t2)
    except Exception:
        pass
    # 最后用正则抓最外层大括号（贪心到最后一个 }，失败则逐段缩）
    m = OBJ_RE.search(t2)
    if m:
        s = m.group(0)
        for end in range(len(s), 0, -1):
            if s[end - 1] != "}":
                continue
            try:
                return json.loads(s[:end])
            except Exception:
                continue
    return None


def normalize_call(obj):
    """把各种"别的函数调用习惯"归一成 {"name":..., "arguments":...}。

    base 模型的真实失败模式（实测 100 条）：
      {"function": "x", "parameters": {...}}                 ← OpenAI/Anthropic 风格
      {"action": {"function": "x", "parameters": {...}}}     ← 多包一层
      {"lat1": ..., "lon1": ...}                             ← 只给参数、无函数名
    这些都是"语义对、schema 错"，严格口径会全判 0。所以额外报一个归一化后的数。
    """
    if not isinstance(obj, dict):
        return None, "not_dict"

    # 去掉常见包装层
    for wrap in ("action", "tool_call", "function_call", "call", "tool"):
        inner = obj.get(wrap)
        if isinstance(inner, dict):
            obj = inner
            break

    name = obj.get("name") or obj.get("function") or obj.get("tool_name")
    args = obj.get("arguments")
    if args is None:
        args = obj.get("parameters", obj.get("args", obj.get("params")))
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            args = None

    if isinstance(name, str) and name.strip():
        return {"name": name.strip(), "arguments": args if isinstance(args, dict) else {}}, "named"
    if isinstance(args, dict) and args:
        return {"name": None, "arguments": args}, "args_only"
    return None, "no_call"


def _as_dict(x):
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        try:
            return json.loads(x) if x.strip() else {}
        except json.JSONDecodeError:
            return {}
    return {}


def norm_val(v):
    if isinstance(v, bool) or isinstance(v, str):
        return str(v).strip()
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    return v


def same_args(pred, gold, lenient=False):
    if not isinstance(pred, dict):
        return False
    p = {k: norm_val(v) for k, v in pred.items()}
    g = {k: norm_val(v) for k, v in gold.items()}
    if lenient:
        return all(k in p and p[k] == v for k, v in g.items())
    return p == g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/workspace/models/Qwen2.5-32B-bnb4bit")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="/workspace/data/glaive_test.jsonl")
    ap.add_argument("--out", default="/workspace/results/glaive.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--four_bit", choices=["1", "0"], default="1")
    ap.add_argument("--lenient", action="store_true", help="参数为超集也算对（默认关闭）")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = []
    with open(args.data, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]
    print(f"[数据] {len(rows)} 条", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    kw = dict(device_map={"": 0}, low_cpu_mem_usage=True, trust_remote_code=True)
    if args.four_bit == "1":
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    else:
        kw["torch_dtype"] = torch.bfloat16

    print("[加载] 底座…", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    if args.adapter:
        from peft import PeftModel
        print(f"[加载] 适配器 {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    n = ok_parse = ok_name = ok_all = ok_strict = ok_sem = 0
    from collections import Counter
    kinds = Counter()

    # 续跑：如果结果文件已有内容，统计已完成的题号并接着算（避免重头再跑）
    done = {}
    if os.path.isfile(args.out) and os.path.getsize(args.out) > 0:
        with open(args.out, encoding="utf-8") as fr:
            for line in fr:
                try:
                    r = json.loads(line)
                    done[r["i"]] = r
                except Exception:
                    continue
        if done:
            print(f"[续跑] 已有 {len(done)} 题结果，将从断点继续", flush=True)

    def acc_row(r):
        return (int(bool(r.get("parse"))), int(bool(r.get("name_ok"))),
                int(bool(r.get("all_ok"))), int(bool(r.get("strict_ok"))),
                int(bool(r.get("sem_ok"))), r.get("kind", "unknown"))

    for r in done.values():
        p_, nm, al, st, sm, kd = acc_row(r)
        ok_parse += p_; ok_name += nm; ok_all += al; ok_strict += st; ok_sem += sm
        kinds[kd] += 1
        n += 1

    mode = "a" if done else "w"
    with open(args.out, mode, encoding="utf-8") as f, torch.no_grad():
        for i, row in enumerate(rows):
            if i in done:
                continue
            msgs = row["messages"][:-1]                 # 去掉 gold assistant
            gold = json.loads(row["messages"][-1]["content"])

            ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                      return_tensors="pt").to("cuda")
            out = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

            raw_pred = extract_json(gen)
            pred, kind = normalize_call(raw_pred)
            p_ok = raw_pred is not None
            # 严格口径：原始输出的键名必须是 name/arguments
            strict_ok = (p_ok and isinstance(raw_pred.get("arguments", None), (dict, str))
                         and str(raw_pred.get("name", "")).strip() == str(gold["name"]).strip()
                         and same_args(_as_dict(raw_pred.get("arguments")),
                                       gold.get("arguments", {}), args.lenient))
            # 归一化口径：允许 function/parameters/包装层
            n_ok = (pred is not None and pred.get("name") is not None
                    and str(pred["name"]).strip() == str(gold["name"]).strip())
            a_ok = n_ok and same_args(pred.get("arguments", {}), gold.get("arguments", {}), args.lenient)

            # 语义口径：参数对就行（不管函数名有没有写、有没有包装层）。
            # 用来量化"53% 只给参数"这类失败——它们其实知道该调什么。
            args_match = same_args(pred.get("arguments", {}), gold.get("arguments", {}), args.lenient) \
                if pred else False
            sem_ok = args_match and (pred.get("name") is None
                                     or str(pred["name"]).strip() == str(gold["name"]).strip())

            n += 1
            ok_parse += p_ok
            ok_name += n_ok
            ok_all += a_ok
            ok_strict += strict_ok
            ok_sem += sem_ok
            kinds[kind] += 1
            f.write(json.dumps({"i": i, "parse": p_ok, "kind": kind, "strict_ok": strict_ok, "sem_ok": sem_ok,
                                "name_ok": n_ok, "all_ok": a_ok,
                                "gold": gold, "pred": pred, "raw_pred": raw_pred, "gen": gen[:800]},
                               ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0:
                print(f"  {i+1}/{len(rows)}  JSON可解析 {ok_parse/n:.3f}  "
                      f"函数名 {ok_name/n:.3f}  端到端 {ok_all/n:.3f}", flush=True)

    print("\n=== 结果 ===")
    print(f"模型            {args.model}")
    print(f"适配器          {args.adapter or '(无，基线)'}")
    print(f"样本            {n}")
    print(f"JSON 可解析率   {ok_parse/n:.4f}  ({ok_parse}/{n})")
    print(f"函数名准确率    {ok_name/n:.4f}  ({ok_name}/{n})")
    print(f"端到端正确率    {ok_all/n:.4f}  ({ok_all}/{n})   ← 主指标（归一化口径）")
    print(f"严格 schema 正确 {ok_strict/n:.4f}  ({ok_strict}/{n})   ← 要求键名就是 name/arguments")
    print(f"语义正确率      {ok_sem/n:.4f}  ({ok_sem}/{n})   ← 参数对就算对，不管 schema")
    print(f"输出形态分布    {dict(kinds)}")
    print(f"明细            {args.out}")
    with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "adapter": args.adapter, "n": n,
                   "parse_rate": ok_parse / n, "name_acc": ok_name / n,
                   "all_acc": ok_all / n, "strict_acc": ok_strict / n,
                   "sem_acc": ok_sem / n, "kinds": dict(kinds),
                   "lenient_args": args.lenient}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
