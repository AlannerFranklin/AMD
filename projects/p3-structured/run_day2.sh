#!/usr/bin/env bash
# run_day2.sh —— 夜间任务跑完后的第二天白班（无需重开实例）
#
#   阶段 1：干净 adapter 的 906 题全量评估（主数字；无超时，支持断点续跑）
#   阶段 2：训练吞吐微基准（batch / max_length / 4bit-vs-bf16，各 5 步）
#   阶段 3：打包
#
# 用法：
#   nohup bash /workspace/AMD/projects/p3-structured/run_day2.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/day2-*.log | head -1)
set -uo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT=/workspace
AMD="$ROOT/AMD"
MODEL="$ROOT/models/Qwen2.5-32B-bnb4bit"
DATA="$ROOT/data_v2"
RES="$ROOT/results"
LOGDIR="$ROOT/logs"
mkdir -p "$RES" "$LOGDIR"

LOG="$LOGDIR/day2-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1
step(){ printf '\n\033[36m=== %s  [%s] ===\033[0m\n' "$*" "$(date +%H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }

echo "日志：$LOG"
step "0 前置检查"
[ -d "$MODEL" ] || die "模型不存在：$MODEL"
[ -d "$ROOT/out/glaive-lora-clean" ] || die "干净 adapter 不存在：$ROOT/out/glaive-lora-clean"
[ -f "$DATA/glaive_test.jsonl" ] || die "data_v2 不存在"
df -h /workspace | tail -1

step "1 干净 adapter：906 题全量评估（无超时，可续跑）"
( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
    --model "$MODEL" --adapter "$ROOT/out/glaive-lora-clean" \
    --data "$DATA/glaive_test.jsonl" \
    --out "$RES/v2_clean_906.jsonl" ) || warn "906 评估失败"
[ -f "$RES/v2_clean_906.jsonl.summary.json" ] && cat "$RES/v2_clean_906.jsonl.summary.json"
ok "阶段 1 结束"

# ---------- 阶段 2：吞吐微基准 ----------
# 每组只跑 5 步，用 tqdm 的 s/it 作为指标。目的是回答：
#   1) batch 2 能不能跑（显存够不够）  2) 改 max_length 对吞吐的影响
#   3) 4bit 反量化 vs bf16 前向的开销差多少
bench() {
  local tag="$1"; shift
  local out="$ROOT/out/bench-$tag"
  local log="$LOGDIR/bench-$tag.log"
  step "基准 $tag"
  rm -rf "$out"
  ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync \
      python train_qlora.py --model "$MODEL" \
        --data "$DATA/glaive_train_4000.jsonl" \
        --max_steps 5 --logging_steps 1 --save_steps 0 \
        --out "$out" "$@" ) > "$log" 2>&1
  local si=$(tr '\r' '\n' < "$log" | grep -oE '[0-9.]+s/it' | tail -1)
  local peak=$(grep -oE '峰值 [0-9.]+ GB' "$log" | tail -1)
  printf '  %-28s %-12s %s\n' "$tag" "${si:-n/a}" "${peak:-}"
}

step "2 吞吐微基准（各 5 步）"
printf '\n  %-28s %-12s %s\n' "配置" "s/step" "峰值显存"
printf '  %s\n' "------------------------------------------------------------"
bench "bs1_ml1024_4bit"  --batch 1 --accum 8 --max_length 1024 --four_bit 1
bench "bs2_ml1024_4bit"  --batch 2 --accum 4 --max_length 1024 --four_bit 1
bench "bs1_ml2048_4bit"  --batch 1 --accum 8 --max_length 2048 --four_bit 1
bench "bs1_ml1024_bf16"  --batch 1 --accum 8 --max_length 1024 --four_bit 0

step "3 打包"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"

step "4 完成"
ls -1 "$RES"/*.summary.json 2>/dev/null
echo "日志：$LOG"
