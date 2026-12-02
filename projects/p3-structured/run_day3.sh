#!/usr/bin/env bash
# run_day3.sh —— 14B 完整链路：训练 → 评估 → 合并成完整模型 → 验证
#
#   1. 下载 14B 4bit 底座（8.4 GB）
#   2. QLoRA 训练 8152 条（约 3.5–4 h）
#   3. 评估 200 题（与 32B 的 93.5% 同口径）
#   4. 合并成完整 bf16 模型（约 28 GB 磁盘，峰值内存 28–40 GB）
#   5. 用合并后的模型再评估 100 题，确认合并无损（±1 pt）
#   6. 打包
#
# 用法：
#   nohup bash /workspace/AMD/projects/p3-structured/run_day3.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/day3-*.log | head -1)
set -uo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT=/workspace
AMD="$ROOT/AMD"
BASE4="$ROOT/models/Qwen2.5-14B-bnb4bit"
DATA="$ROOT/data_v2"
RES="$ROOT/results"
OUT="$ROOT/out"
LOGDIR="$ROOT/logs"
ADP="$OUT/glaive-lora-14b"
MERGED="$ROOT/models/Qwen2.5-14B-merged"
mkdir -p "$RES" "$LOGDIR" "$ROOT/models"

LOG="$LOGDIR/day3-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1
step(){ printf '\n\033[36m=== %s  [%s] ===\033[0m\n' "$*" "$(date +%H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }

echo "日志：$LOG"
step "0 前置检查"
[ -f "$DATA/glaive_train.jsonl" ] || die "data_v2 不存在"
df -h /workspace | tail -1
FREE_G=$(df -BG --output=avail /workspace | tail -1 | tr -dc '0-9'); FREE_G=${FREE_G:-0}
# 需要：14B 4bit 8.4G + 合并后 28G + 余量
[ "$FREE_G" -lt 55 ] && die "磁盘只剩 ${FREE_G}G，需要 ≥55G（14B 4bit 8.4G + 合并模型 28G + 余量）"

step "1 下载 14B 4bit 底座（8.4 GB）"
if [ -f "$BASE4/config.json" ]; then
  ok "已存在：$(du -sh "$BASE4" | cut -f1)"
else
  modelscope download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit --local_dir "$BASE4" || die "下载失败"
  ok "下载完成：$(du -sh "$BASE4" | cut -f1)"
fi

step "2 QLoRA 训练 8152 条"
if [ -f "$ADP/run_meta.json" ]; then
  ok "adapter 已存在，跳过训练"
else
  ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync \
      python train_qlora.py --model "$BASE4" \
        --data "$DATA/glaive_train.jsonl" \
        --max_length 1024 --epochs 1 --logging_steps 20 --save_steps 0 \
        --out "$ADP" ) || die "14B 训练失败"
  ok "训练完成"
fi
[ -f "$ADP/run_meta.json" ] && cat "$ADP/run_meta.json"

step "3 评估 200 题（同口径）"
( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
    --model "$BASE4" --adapter "$ADP" \
    --data "$DATA/glaive_test.jsonl" --limit 200 \
    --out "$RES/v2_14b_200.jsonl" ) || warn "14B 评估失败"
[ -f "$RES/v2_14b_200.jsonl.summary.json" ] && cat "$RES/v2_14b_200.jsonl.summary.json"

step "4 合并成完整模型（约 28 GB，最吃内存）"
if [ -f "$MERGED/config.json" ]; then
  ok "合并模型已存在，跳过"
else
  free -g | head -2
  python "$AMD/tools/merge_lora.py" --base "$BASE4" --adapter "$ADP" --out "$MERGED" \
    || warn "从 4bit 底座合并失败——可改下 bf16 底座再合并（见 merge_lora.py 提示）"
fi

step "5 合并后验证 100 题（应与 adapter 版本一致，±1 pt）"
if [ -f "$MERGED/config.json" ]; then
  ( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
      --model "$MERGED" \
      --data "$DATA/glaive_test.jsonl" --limit 100 \
      --out "$RES/v2_14b_merged_100.jsonl" ) || warn "合并模型评估失败"
  [ -f "$RES/v2_14b_merged_100.jsonl.summary.json" ] && cat "$RES/v2_14b_merged_100.jsonl.summary.json"
else
  warn "没有合并模型，跳过第 5 步"
fi

step "6 打包"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"

step "7 完成"
ls -1 "$RES"/v2_14b*.json 2>/dev/null
df -h /workspace | tail -1
echo "日志：$LOG"
