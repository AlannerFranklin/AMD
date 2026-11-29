#!/usr/bin/env bash
# run_today.sh —— D1 的两个实验，一条命令跑完（约 3 小时）
#
#   实验 1（≈30 分钟）：难子集（参数≥3）上评估 base 与微调后模型 → 93% 的真实含金量
#   实验 2（≈2.4 小时）：用 2000 条训练 → 与 8156 条版本在同一批题上对比 → 数据量-效果曲线左端点
#
# 用法（实例上，务必 nohup）：
#   nohup bash /workspace/AMD/projects/p3-structured/run_today.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/today-*.log | head -1)
#
# 依赖：模型已下载、数据已就绪、adapter /workspace/out/glaive-lora 已存在
set -uo pipefail

ROOT=/workspace
AMD="$ROOT/AMD"
MODEL="$ROOT/models/Qwen2.5-32B-bnb4bit"
ADP="$ROOT/out/glaive-lora"
DATA="$ROOT/data"
RES="$ROOT/results"
LOGDIR="$ROOT/logs"
mkdir -p "$RES" "$LOGDIR"
LOG="$LOGDIR/today-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1

HARD_N="${HARD_N:-300}"     # 难子集评估最多多少题（控时间）
MIN_ARGS="${MIN_ARGS:-3}"   # 难子集阈值
SCALE_N="${SCALE_N:-2000}"  # 规模对照的数据量
EVAL_N="${EVAL_N:-200}"     # 规模对照的评估题数（与 8156 版本同口径对比）

step(){ printf '\n\033[36m=== %s  (%s) ===\033[0m\n' "$*" "$(date +%m-%d\ %H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }

echo "日志：$LOG"

step "0 前置检查"
df -h /workspace | tail -1
python -c "import torch;assert torch.version.hip;print('torch',torch.__version__,'hip',torch.version.hip)" || die "torch 不是 ROCm 版"
[ -d "$MODEL" ] || die "模型不存在：$MODEL"
[ -d "$ADP" ] || die "adapter 不存在：$ADP（先确认 /workspace/out/glaive-lora）"
[ -f "$DATA/glaive_test.jsonl" ] || die "数据不存在：$DATA/glaive_test.jsonl"
ok "前置检查通过"

step "1 构造难子集（参数 ≥ $MIN_ARGS）"
python "$AMD/projects/p3-structured/make_hard_subset.py" \
  --train "$DATA/glaive_train.jsonl" --test "$DATA/glaive_test.jsonl" \
  --outdir "$DATA" --min-args "$MIN_ARGS" || die "难子集构造失败"
HARD_TEST="$DATA/glaive_test_hard.jsonl"
NHARD=$(wc -l < "$HARD_TEST")
ok "难子集测试集 $NHARD 条"
[ "$NHARD" -lt 20 ] && warn "难子集太小（<$NHARD 条），考虑 --min-args 2"

step "2 难子集：基线评估（≤$HARD_N 题）"
( cd "$AMD/projects/p3-structured" && \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout 3600 python eval_glaive.py \
    --model "$MODEL" --data "$HARD_TEST" --limit "$HARD_N" \
    --out "$RES/hard_base.jsonl" ) || warn "基线难子集评估失败"
[ -f "$RES/hard_base.jsonl.summary.json" ] && cat "$RES/hard_base.jsonl.summary.json"

step "3 难子集：微调后评估（同 ≤$HARD_N 题）"
( cd "$AMD/projects/p3-structured" && \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout 3600 python eval_glaive.py \
    --model "$MODEL" --adapter "$ADP" --data "$HARD_TEST" --limit "$HARD_N" \
    --out "$RES/hard_ft.jsonl" ) || warn "微调后难子集评估失败"
[ -f "$RES/hard_ft.jsonl.summary.json" ] && cat "$RES/hard_ft.jsonl.summary.json"

step "4 规模对照：用前 $SCALE_N 条训练（约 $(( SCALE_N * 31 / 60 / 60 ))h）"
head -n "$SCALE_N" "$DATA/glaive_train.jsonl" > "$DATA/glaive_train_${SCALE_N}.jsonl"
OUTDIR="$ROOT/out/glaive-lora-${SCALE_N}"
( cd "$AMD/projects/p1-32b-qlora" && \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LOAD_WORKERS=sync timeout 21600 python train_qlora.py \
    --model "$MODEL" --data "$DATA/glaive_train_${SCALE_N}.jsonl" \
    --max_length 1024 --epochs 1 --logging_steps 20 --save_steps 0 \
    --out "$OUTDIR" ) || die "训练失败"
[ -f "$OUTDIR/run_meta.json" ] && cat "$OUTDIR/run_meta.json"
ok "训练完成：$OUTDIR"

step "5 规模对照：$EVAL_N 题评估（与 8156 版本同口径）"
( cd "$AMD/projects/p3-structured" && \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout 3600 python eval_glaive.py \
    --model "$MODEL" --adapter "$OUTDIR" --data "$DATA/glaive_test.jsonl" \
    --limit "$EVAL_N" --out "$RES/glaive_ft_${SCALE_N}_${EVAL_N}.jsonl" ) || warn "评估失败"

step "6 把 8156 版本在前 $EVAL_N 题上的成绩也算出来（同口径对比）"
python - "$RES/glaive_ft_906.jsonl" "$EVAL_N" "$RES/big_on_first${EVAL_N}.json" <<'PY'
import json, sys, os
p, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if not os.path.isfile(p):
    print(f"[skip] 找不到 {p}"); sys.exit(0)
rows = []
with open(p, encoding="utf-8") as f:
    for line in f:
        try: rows.append(json.loads(line))
        except Exception: pass
rows = [r for r in rows if r["i"] < n]
if not rows:
    print("[skip] 没有可比样本"); sys.exit(0)
m = len(rows); g = lambda k: sum(1 for r in rows if r.get(k)) / m
res = {"n": m, "parse": g("parse"), "name": g("name_ok"),
       "strict": g("strict_ok"), "all": g("all_ok")}
json.dump(res, open(out, "w"), indent=2, ensure_ascii=False)
print("8156 版本在前", m, "题上的成绩:", json.dumps(res, ensure_ascii=False))
PY

step "7 打包带走"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"

step "8 完成"
echo "结果目录：$RES"
ls -l "$RES"/*.summary.json 2>/dev/null
echo
echo "把上面这些 summary 发回给 lead 即可。"
echo "提醒：实例上无法 push GitHub，结果靠 tools/artifacts.sh 打出的 tgz 拷回本机。"
