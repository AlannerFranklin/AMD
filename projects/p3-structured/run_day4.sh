#!/usr/bin/env bash
# run_day4.sh —— 今天的三件事，按顺序跑：
#
#   A. 干扰函数实验：给测试集加 2/3 个候选函数，测"能不能选对"
#      用 14B 合并模型（快）+ 32B clean adapter 各测一遍
#   B. 验证 batch=2 的精度：用 bs2×accum4 重训 14B，评估 200 题对比 93.5%
#   C. 推理吞吐：14B 合并模型 vs 32B+adapter 的 tokens/s 与显存
#
# 用法：
#   nohup bash /workspace/AMD/projects/p3-structured/run_day4.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/day4-*.log | head -1)
set -uo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT=/workspace
AMD="$ROOT/AMD"
MODEL32="$ROOT/models/Qwen2.5-32B-bnb4bit"
M14="$ROOT/models/Qwen2.5-14B-merged"
ADP32="$ROOT/out/glaive-lora-clean"
DATA="$ROOT/data_v2"
RES="$ROOT/results"
OUT="$ROOT/out"
LOGDIR="$ROOT/logs"
mkdir -p "$RES" "$LOGDIR"

LOG="$LOGDIR/day4-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1
step(){ printf '\n\033[36m=== %s  [%s] ===\033[0m\n' "$*" "$(date +%H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }
evalrun(){  # evalrun <model> <adapter|-> <data> <limit> <out>
  local M="$1" A="$2" D="$3" L="$4" O="$5"
  local ARGS=(--model "$M" --data "$D" --out "$O")
  [ "$A" != "-" ] && ARGS+=(--adapter "$A")
  [ "$L" != "0" ] && ARGS+=(--limit "$L")
  ( cd "$AMD/projects/p3-structured" && python eval_glaive.py "${ARGS[@]}" ) || warn "评估失败：$O"
  [ -f "$O.summary.json" ] && cat "$O.summary.json"
}

echo "日志：$LOG"
step "0 前置检查"
for p in "$MODEL32" "$M14" "$DATA/glaive_test.jsonl"; do [ -e "$p" ] || die "缺少 $p"; done
df -h /workspace | tail -1
free -g | head -2

step "=== A1 构造干扰函数测试集（k=2,3）==="
( cd "$AMD/projects/p3-structured" && python make_distractor_set.py \
    --train "$DATA/glaive_train.jsonl" --test "$DATA/glaive_test.jsonl" \
    --outdir "$DATA" --k 2 3 ) || die "干扰集构造失败"

step "=== A2 14B 合并模型：k=1（基线）/ k=2 / k=3，各 200 题 ==="
evalrun "$M14" - "$DATA/glaive_test.jsonl"        200 "$RES/k1_14b_200.jsonl"
evalrun "$M14" - "$DATA/glaive_test_k2.jsonl"     200 "$RES/k2_14b_200.jsonl"
evalrun "$M14" - "$DATA/glaive_test_k3.jsonl"     200 "$RES/k3_14b_200.jsonl"

step "=== A3 32B clean adapter：k=3，200 题（看大模型选函数是否更强）==="
evalrun "$MODEL32" "$ADP32" "$DATA/glaive_test_k3.jsonl" 200 "$RES/k3_32b_200.jsonl"

step "=== B 验证 batch=2：14B 重训（bs2×accum4），评估 200 题 ==="
B2="$ROOT/models/Qwen2.5-14B-bnb4bit"
if [ -f "$OUT/glaive-lora-14b-bs2/run_meta.json" ]; then
  ok "bs2 adapter 已存在，跳过训练"
else
  # bs2 训练需要 14B 底座；优先用 4bit（快），没有再下
  if [ ! -f "$B2/config.json" ]; then
    modelscope download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit --local_dir "$B2" || die "4bit 底座下载失败"
  fi
  ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync \
      python train_qlora.py --model "$B2" \
        --data "$DATA/glaive_train.jsonl" --four_bit 1 \
        --batch 2 --accum 4 --max_length 1024 --epochs 1 \
        --logging_steps 20 --save_steps 0 \
        --out "$OUT/glaive-lora-14b-bs2" ) || warn "bs2 训练失败"
fi
evalrun "$B2" "$OUT/glaive-lora-14b-bs2" "$DATA/glaive_test.jsonl" 200 "$RES/bs2_14b_200.jsonl"

step "=== C 推理吞吐 ==="
python "$AMD/tools/bench_infer.py" --model "$M14" \
  --data "$DATA/glaive_test.jsonl" --n 16 --batch 1 --max_new_tokens 64 --tag "14B-merged bf16 bs1"
python "$AMD/tools/bench_infer.py" --model "$MODEL32" --adapter "$ADP32" \
  --data "$DATA/glaive_test.jsonl" --n 8 --batch 1 --max_new_tokens 64 --tag "32B+adapter 4bit bs1"

step "=== 汇总 ==="
printf '\n%-34s %-10s\n' "配置" "严格 schema"
printf '%s\n' "------------------------------------------"
for f in k1_14b_200 k2_14b_200 k3_14b_200 k3_32b_200 bs2_14b_200; do
  p="$RES/$f.jsonl.summary.json"
  if [ -f "$p" ]; then
    v=$(python -c "import json;print('%.4f'%json.load(open('$p'))['strict_acc'])" 2>/dev/null)
    printf '%-34s %-10s\n' "$f" "${v:-n/a}"
  else
    printf '%-34s %-10s\n' "$f" "缺失"
  fi
done

step "=== 打包 ==="
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"
ls -lh "$ROOT"/artifacts-*.tgz 2>/dev/null | tail -2
echo "[day4] 完成于 $(date +%F\ %H:%M:%S)"
