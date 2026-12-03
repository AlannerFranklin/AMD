#!/usr/bin/env bash
# run_day5.sh —— 定向补数据闭环：错误分析 → 过采样 → 重训 → 评估 → 打包
#
#   1. 错误分析（CPU，30 秒）
#   2. 对高频失败函数过采样 3×（CPU，10 秒）
#   3. 下载 14B 4bit 底座（8.4 GB）
#   4. 训练（bs2，约 3 小时）
#   5. 评估 200 题 + 906 题（对比基线 93.5% / 93.71%）
#   6. 打包
#
# 用法：
#   nohup bash /workspace/AMD/projects/p3-structured/run_day5.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/day5-*.log | head -1)
set -uo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT=/workspace
AMD="$ROOT/AMD"
B14="$ROOT/models/Qwen2.5-14B-bnb4bit"
DATA="$ROOT/data_v2"
RES="$ROOT/results"
OUT="$ROOT/out"
LOGDIR="$ROOT/logs"
ADP="$OUT/glaive-lora-14b-patch"
mkdir -p "$RES" "$LOGDIR" "$ROOT/models"

LOG="$LOGDIR/day5-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1
step(){ printf '\n\033[36m=== %s  [%s] ===\033[0m\n' "$*" "$(date +%H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }

echo "日志：$LOG"
step "0 前置检查"
[ -f "$DATA/glaive_train.jsonl" ] || die "data_v2 不存在"
[ -f "$RES/v2_clean_906.jsonl" ] || die "缺少 906 逐题结果（是否解包了 day5-seed.tgz？）"
df -h /workspace | tail -1

step "1 错误分析"
python "$AMD/tools/error_analysis.py" \
  --results "$RES/v2_clean_906.jsonl" \
  --data "$DATA/glaive_test.jsonl" \
  --out "$RES/error_analysis.json" --show 2 || warn "错误分析失败"
ok "错误分析完成"

step "2 定向过采样 3×（高频失败函数）"
python "$AMD/projects/p3-structured/make_targeted_patch.py" \
  --train "$DATA/glaive_train.jsonl" \
  --analysis "$RES/error_analysis.json" \
  --top 6 --factor 3 \
  --out "$DATA/glaive_train_patch.jsonl" || die "过采样失败"

step "3 下载 14B 4bit 底座（8.4 GB）"
if [ -f "$B14/config.json" ]; then
  ok "已存在：$(du -sh "$B14" | cut -f1)"
else
  modelscope download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit --local_dir "$B14" || die "下载失败"
fi

step "4 训练（bs=2 × accum=4，过采样数据）"
if [ -f "$ADP/run_meta.json" ]; then
  ok "adapter 已存在，跳过训练"
else
  ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync \
      python train_qlora.py --model "$B14" \
        --data "$DATA/glaive_train_patch.jsonl" --four_bit 1 \
        --batch 2 --accum 4 --max_length 1024 --epochs 1 \
        --logging_steps 20 --save_steps 0 \
        --out "$ADP" ) || die "训练失败"
fi
[ -f "$ADP/run_meta.json" ] && cat "$ADP/run_meta.json"

step "5 评估 200 题（对比 14B bs2 基线 93.5%）"
( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
    --model "$B14" --adapter "$ADP" \
    --data "$DATA/glaive_test.jsonl" --limit 200 \
    --out "$RES/patch_14b_200.jsonl" ) || warn "200 题评估失败"
[ -f "$RES/patch_14b_200.jsonl.summary.json" ] && cat "$RES/patch_14b_200.jsonl.summary.json"

step "6 评估 906 题（对比 clean 32B 基线 93.71%）"
( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
    --model "$B14" --adapter "$ADP" \
    --data "$DATA/glaive_test.jsonl" \
    --out "$RES/patch_14b_906.jsonl" ) || warn "906 题评估失败"
[ -f "$RES/patch_14b_906.jsonl.summary.json" ] && cat "$RES/patch_14b_906.jsonl.summary.json"

step "7 对比汇总"
printf '\n%-30s %-12s\n' "配置" "严格 schema"
printf '%s\n' "----------------------------------------"
for pair in "clean32B_906:$RES/v2_clean_906.jsonl.summary.json" \
            "bs2_14b_200:$RES/bs2_14b_200.jsonl.summary.json" \
            "patch_14b_200:$RES/patch_14b_200.jsonl.summary.json" \
            "patch_14b_906:$RES/patch_14b_906.jsonl.summary.json"; do
  name="${pair%%:*}"; path="${pair#*:}"
  if [ -f "$path" ]; then
    v=$(python -c "import json;print('%.4f'%json.load(open('$path'))['strict_acc'])" 2>/dev/null)
    printf '%-30s %-12s\n' "$name" "${v:-n/a}"
  else
    printf '%-30s %-12s\n' "$name" "缺失"
  fi
done

step "8 打包"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"
ls -lh "$ROOT"/artifacts-*.tgz 2>/dev/null | tail -2
echo "[day5] 完成于 $(date +%F\ %H:%M:%S)"
