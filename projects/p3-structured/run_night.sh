#!/usr/bin/env bash
# run_night.sh —— 一次跑完今天的 5 个任务（无人值守，约 14 小时）
#
# 设计要点：
#   1. 所有新评估都用**修正后的标签**（data_v2），保证旧 adapter / 干净 adapter / 4000 条版本
#      在同一套标签、同一批题上可比。
#   2. 旧的 906 结果用 rescore 工具映射到新标签，不用重跑 GPU。
#   3. 每阶段独立失败不影响后续；最后统一打包 + 打印对比表。
#
# 用法（实例上，务必 nohup）：
#   nohup bash /workspace/AMD/projects/p3-structured/run_night.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/night-*.log | head -1)
#
# 可调：
#   CLEAN_N=8156      干净重训的样本数（默认全量）
#   MID_N=4000        曲线中点的样本数
#   SKIP_TRAIN_MID=1  跳过 4000 条训练（时间不够时）
set -uo pipefail

# 关键：必须是真正的 export。
# 用 ENV='A=1 B=2' 再 \ cmd 会因为变量展开后 A=1 不是赋值而报 
# 'A=1: command not found'（2026-11-30 实际踩过）
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT=/workspace
AMD="$ROOT/AMD"
MODEL="$ROOT/models/Qwen2.5-32B-bnb4bit"
DATA_V1="$ROOT/data"          # 旧数据（含脏标签）
DATA_V2="$ROOT/data_v2"       # 修正后数据
RES="$ROOT/results"
OUT="$ROOT/out"
LOGDIR="$ROOT/logs"
CLEAN_N="${CLEAN_N:-8156}"
MID_N="${MID_N:-4000}"
SKIP_TRAIN_MID=${SKIP_TRAIN_MID:-0}
# 评估超时：原来写死 5400（90 分钟），实测 906 题在这台机器上要 ~2 小时会被砍断。
# 改成可配置的 4 小时；CPU 只做守门，不要当成性能假设。
EVAL_TIMEOUT=${EVAL_TIMEOUT:-14400}
mkdir -p "$RES" "$LOGDIR" "$DATA_V2"

LOG="$LOGDIR/night-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1
step(){ printf '\n\033[36m=== %s  [%s] ===\033[0m\n' "$*" "$(date +%H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }


echo "日志：$LOG"

step "0 前置检查"
df -h /workspace | tail -1
python -c "import torch;assert torch.version.hip;print('hip',torch.version.hip)" || die "torch 不是 ROCm 版"
[ -d "$MODEL" ] || die "模型不存在：$MODEL"
[ -f "$DATA_V1/glaive_test.jsonl" ] || die "旧数据不存在（先解包 artifacts）"
ok "前置检查通过"

step "1 用修正后的 parser 生成 data_v2"
if [ -f "$DATA_V2/glaive_train.jsonl" ] && [ -f "$DATA_V2/glaive_test.jsonl" ]; then
  ok "data_v2 已存在：train $(wc -l < "$DATA_V2/glaive_train.jsonl") / test $(wc -l < "$DATA_V2/glaive_test.jsonl")"
else
  ( cd "$AMD/projects/p3-structured" && python prep_glaive.py --limit 20000 \
      --out-train "$DATA_V2/glaive_train.jsonl" --out-test "$DATA_V2/glaive_test.jsonl" ) \
    || die "data_v2 生成失败"
fi

step "2 任务1：用修正标签重打分旧 adapter（CPU，10 秒）"
if [ -f "$RES/glaive_ft_906.jsonl" ]; then
  ( cd "$AMD/projects/p3-structured" && python rescore_fixed_gold.py \
      --old-test "$DATA_V1/glaive_test.jsonl" \
      --results  "$RES/glaive_ft_906.jsonl" \
      --new-test "$DATA_V2/glaive_test.jsonl" \
      --align index \
      --out      "$RES/rescore_ft_906.json" ) || warn "重打分失败"
  ok "重打分完成"
else
  warn "缺少 $RES/glaive_ft_906.jsonl，跳过"
fi

step "3 任务2：续跑 2000 条 adapter 评估（修正标签，200 题）"
if [ -d "$OUT/glaive-lora-2000" ]; then
  ( cd "$AMD/projects/p3-structured" && timeout "$EVAL_TIMEOUT" python eval_glaive.py \
      --model "$MODEL" --adapter "$OUT/glaive-lora-2000" \
      --data "$DATA_V2/glaive_test.jsonl" --limit 200 \
      --out "$RES/v2_2000_200.jsonl" ) || warn "2000 条评估失败"
  ok "2000 条评估完成"
else
  warn "缺少 $OUT/glaive-lora-2000，跳过"
fi

step "4 任务3：干净数据重训 $CLEAN_N 条（约 8.3 小时）"
if [ -f "$OUT/glaive-lora-clean/run_meta.json" ]; then
  ok "干净 adapter 已存在，跳过训练"
else
  head -n "$CLEAN_N" "$DATA_V2/glaive_train.jsonl" > "$DATA_V2/glaive_train_${CLEAN_N}.jsonl"
  ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync timeout 43200 \
      python train_qlora.py --model "$MODEL" \
      --data "$DATA_V2/glaive_train_${CLEAN_N}.jsonl" \
      --max_length 1024 --epochs 1 --logging_steps 20 --save_steps 0 \
      --out "$OUT/glaive-lora-clean" ) || die "干净数据训练失败"
  ok "干净 adapter 训练完成"
fi

step "5 干净 adapter 评估：200 题（曲线用）+ 906 题（主数字）"
if [ -d "$OUT/glaive-lora-clean" ]; then
  ( cd "$AMD/projects/p3-structured" && timeout "$EVAL_TIMEOUT" python eval_glaive.py \
      --model "$MODEL" --adapter "$OUT/glaive-lora-clean" \
      --data "$DATA_V2/glaive_test.jsonl" --limit 200 \
      --out "$RES/v2_clean_200.jsonl" ) || warn "clean 200 题评估失败"
  ( cd "$AMD/projects/p3-structured" && timeout "$EVAL_TIMEOUT" python eval_glaive.py \
      --model "$MODEL" --adapter "$OUT/glaive-lora-clean" \
      --data "$DATA_V2/glaive_test.jsonl" \
      --out "$RES/v2_clean_906.jsonl" ) || warn "clean 906 题评估失败"
fi

if [ "$SKIP_TRAIN_MID" = "1" ]; then
  warn "SKIP_TRAIN_MID=1，跳过 $MID_N 条训练"
else
  step "6 任务4：数据量曲线中点 $MID_N 条（约 4.3 小时）"
  if [ -f "$OUT/glaive-lora-${MID_N}/run_meta.json" ]; then
    ok "中点 adapter 已存在，跳过训练"
  else
    head -n "$MID_N" "$DATA_V2/glaive_train.jsonl" > "$DATA_V2/glaive_train_${MID_N}.jsonl"
    ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync timeout 28800 \
        python train_qlora.py --model "$MODEL" \
        --data "$DATA_V2/glaive_train_${MID_N}.jsonl" \
        --max_length 1024 --epochs 1 --logging_steps 20 --save_steps 0 \
        --out "$OUT/glaive-lora-${MID_N}" ) || warn "中点训练失败"
  fi
  step "7 中点 adapter 评估（200 题，同口径）"
  ( cd "$AMD/projects/p3-structured" && timeout "$EVAL_TIMEOUT" python eval_glaive.py \
      --model "$MODEL" --adapter "$OUT/glaive-lora-${MID_N}" \
      --data "$DATA_V2/glaive_test.jsonl" --limit 200 \
      --out "$RES/v2_mid${MID_N}_200.jsonl" ) || warn "中点评估失败"
fi

step "8 汇总对比（同一套修正标签，同 200 题）"
python - "$RES" <<'PY'
import glob, json, os, sys
res = sys.argv[1]
def g(p):
    if not os.path.isfile(p): return None
    try: return json.load(open(p, encoding="utf-8"))
    except Exception: return None

rows = []
# 旧 adapter：用 rescore 的结果（修正标签下）
r = g(os.path.join(res, "rescore_ft_906.json"))
if r: rows.append(("8156（旧标签训练，修正后重打分）", r["summary"].get("acc_new")))
# 干净 adapter
for tag, f in (("clean 200", "v2_clean_200.jsonl.summary.json"),
               ("clean 906", "v2_clean_906.jsonl.summary.json"),
               ("2000", "v2_2000_200.jsonl.summary.json")):
    s = g(os.path.join(res, f))
    if s: rows.append((tag, s.get("strict_acc")))
for p in sorted(glob.glob(os.path.join(res, "v2_mid*_200.jsonl.summary.json"))):
    s = g(p)
    if s: rows.append((os.path.basename(p).split("_")[1], s.get("strict_acc")))

print(f"{'配置':<34} {'严格 schema':>12}")
print("-" * 48)
for name, acc in rows:
    print(f"{name:<34} {('%.4f' % acc) if isinstance(acc, float) else 'n/a':>12}")
print()
print("注：旧 adapter 的 acc_new 是『修正标签后重打分』，与 clean 系列同一套标签，可直接比较。")
PY

step "9 打包"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"

step "10 完成"
echo "结果目录：$RES"
ls -1 "$RES"/*.summary.json 2>/dev/null
echo "日志：$LOG"
