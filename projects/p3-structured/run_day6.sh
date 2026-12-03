#!/usr/bin/env bash
# run_day6.sh —— 数据内容修正 → 重训 → 评估（针对"过采样无效"这个阴性结果）
#
#   A. 用 normalize_targets.py 修数据（枚举归一 + 字段补齐 + 丢残缺 + 去重）
#   B. 重训 14B（bs2，约 3 小时）
#   C. 评估 906 题（主结论）
#   D. 打包
#
# 用法：
#   nohup bash /workspace/AMD/projects/p3-structured/run_day6.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/day6-*.log | head -1)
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
ADP="$OUT/glaive-lora-14b-norm"
mkdir -p "$RES" "$LOGDIR" "$ROOT/models"

LOG="$LOGDIR/day6-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1
step(){ printf '\n\033[36m=== %s  [%s] ===\033[0m\n' "$*" "$(date +%H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }
acc(){ python -c "import json;print('%.4f'%json.load(open('$1'))['strict_acc'])" 2>/dev/null || echo n/a; }

echo "日志：$LOG"
step "0 前置检查"
[ -f "$DATA/glaive_train.jsonl" ] || die "data_v2 训练集不存在"
[ -f "$DATA/glaive_test.jsonl" ] || die "data_v2 测试集不存在"
df -h /workspace | tail -1

step "A 数据内容修正（枚举/字段/去重）"
[ -f "$DATA/glaive_train_norm.jsonl" ] || \
  python "$AMD/tools/normalize_targets.py" \
    --train "$DATA/glaive_train.jsonl" \
    --out "$DATA/glaive_train_norm.jsonl" \
    --report "$RES/normalize_report.json" || die "数据修正失败"
ok "修正后训练集：$(wc -l < "$DATA/glaive_train_norm.jsonl") 条"

step "B 下载 14B 4bit 底座（8.4 GB）"
if [ -f "$B14/config.json" ]; then ok "已存在"; else
  modelscope download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit --local_dir "$B14" || die "下载失败"
fi

step "C 训练（bs2 × accum4，修正后数据，约 3 小时）"
if [ -f "$ADP/run_meta.json" ]; then
  ok "adapter 已存在，跳过"
else
  ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync \
      python train_qlora.py --model "$B14" \
        --data "$DATA/glaive_train_norm.jsonl" --four_bit 1 \
        --batch 2 --accum 4 --max_length 1024 --epochs 1 \
        --logging_steps 20 --save_steps 0 \
        --out "$ADP" ) || die "训练失败"
fi
[ -f "$ADP/run_meta.json" ] && cat "$ADP/run_meta.json"

step "D 评估 200 题 + 906 题"
( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
    --model "$B14" --adapter "$ADP" --data "$DATA/glaive_test.jsonl" --limit 200 \
    --out "$RES/norm_14b_200.jsonl" ) || warn "200 题评估失败"
( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
    --model "$B14" --adapter "$ADP" --data "$DATA/glaive_test.jsonl" \
    --out "$RES/norm_14b_906.jsonl" ) || warn "906 题评估失败"

step "E 对比"
printf '\n%-34s %-10s\n' "配置" "严格 schema"
printf '%s\n' "------------------------------------------------"
printf '%-34s %-10s\n' "14B bs2 原数据(200)"      "$([ -f "$RES/bs2_14b_200.jsonl.summary.json" ] && acc "$RES/bs2_14b_200.jsonl.summary.json")"
printf '%-34s %-10s\n' "14B bs2 过采样(200)"      "$([ -f "$RES/patch_14b_200.jsonl.summary.json" ] && acc "$RES/patch_14b_200.jsonl.summary.json")"
printf '%-34s %-10s\n' "14B bs2 内容修正(200)"    "$([ -f "$RES/norm_14b_200.jsonl.summary.json" ] && acc "$RES/norm_14b_200.jsonl.summary.json")"
printf '%-34s %-10s\n' "14B bs2 内容修正(906)"    "$([ -f "$RES/norm_14b_906.jsonl.summary.json" ] && acc "$RES/norm_14b_906.jsonl.summary.json")"
printf '%-34s %-10s\n' "32B clean(906，参考)"     "$([ -f "$RES/v2_clean_906.jsonl.summary.json" ] && acc "$RES/v2_clean_906.jsonl.summary.json")"

step "F 打包"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"
ls -lh "$ROOT"/artifacts-*.tgz 2>/dev/null | tail -2
echo "[day6] 完成于 $(date +%F\ %H:%M:%S)"
