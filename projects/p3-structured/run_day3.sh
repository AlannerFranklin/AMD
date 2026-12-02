#!/usr/bin/env bash
# run_day3.sh —— 14B 完整链路（**bf16 底座**，为的是合并零风险）
#
#   1. 下载 Qwen2.5-14B-Instruct（bf16，约 28 GB）
#   2. LoRA 训练 8152 条（--four_bit 0，显存吃紧时自动退回 4bit）
#   3. 评估 200 题（与 32B 的 93.5% 同口径）
#   4. 合并成完整模型（bf16 底座 + adapter，无兼容问题）
#   5. 合并后评估 100 题验证（应与 adapter 版本一致，±1 pt）
#   6. 删除 28 GB 的原始 bf16 底座释放磁盘（保留合并模型）
#   7. 打包
#
# 用法：
#   nohup bash /workspace/AMD/projects/p3-structured/run_day3.sh > /dev/null 2>&1 &
set -uo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT=/workspace
AMD="$ROOT/AMD"
BASE="$ROOT/models/Qwen2.5-14B-Instruct"        # bf16 底座
BASE4="$ROOT/models/Qwen2.5-14B-bnb4bit"        # 仅在 bf16 训练 OOM 时作为 fallback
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
freeg(){ df -BG --output=avail /workspace | tail -1 | tr -dc '0-9'; }

echo "日志：$LOG"
step "0 前置检查"
[ -f "$DATA/glaive_train.jsonl" ] || die "data_v2 不存在"
df -h /workspace | tail -1
FREE=$(freeg); FREE=${FREE:-0}
# 需要：bf16 底座 28G + 合并模型 28G + 现有 32B 19G + 余量
[ "$FREE" -lt 60 ] && die "磁盘只剩 ${FREE}G，需要 ≥60G（峰值：已用25G + bf16底座28G + 合并模型28G）"
free -g | head -2

step "0.5 清理已过期的旧包（保留今天的 artifacts-1202-*.tgz）"
for f in "$ROOT"/artifacts-1129-*.tgz; do
  [ -f "$f" ] && rm -f "$f" && ok "已删除旧包 $(basename "$f")"
done
df -h /workspace | tail -1

step "1 下载 14B bf16 底座（约 28 GB）"
if [ -f "$BASE/config.json" ] && [ "$(ls "$BASE"/*.safetensors 2>/dev/null | wc -l)" -ge 1 ]; then
  ok "已存在：$(du -sh "$BASE" | cut -f1)"
else
  modelscope download --model Qwen/Qwen2.5-14B-Instruct --local_dir "$BASE" || die "下载失败"
  ok "下载完成：$(du -sh "$BASE" | cut -f1)"
fi

step "2 LoRA 训练 8152 条（bf16 底座，--four_bit 0）"
if [ -f "$ADP/run_meta.json" ]; then
  ok "adapter 已存在，跳过训练"
else
  ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync \
      python train_qlora.py --model "$BASE" \
        --data "$DATA/glaive_train.jsonl" --four_bit 0 \
        --max_length 1024 --epochs 1 --logging_steps 20 --save_steps 0 \
        --out "$ADP" )
  if [ ! -f "$ADP/run_meta.json" ]; then
    warn "bf16 训练失败（可能 OOM），退回 4bit 底座"
    if [ ! -f "$BASE4/config.json" ]; then
      modelscope download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit --local_dir "$BASE4" || die "4bit 底座下载失败"
    fi
    ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync \
        python train_qlora.py --model "$BASE4" \
          --data "$DATA/glaive_train.jsonl" --four_bit 1 \
          --max_length 1024 --epochs 1 --logging_steps 20 --save_steps 0 \
          --out "$ADP" ) || die "14B 训练两次都失败"
  fi
  ok "训练完成"
fi
[ -f "$ADP/run_meta.json" ] && cat "$ADP/run_meta.json"

step "3 评估 200 题（同口径）"
EVAL_BASE="$BASE"; [ -f "$BASE/config.json" ] || EVAL_BASE="$BASE4"
( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
    --model "$EVAL_BASE" --adapter "$ADP" \
    --data "$DATA/glaive_test.jsonl" --limit 200 \
    --out "$RES/v2_14b_200.jsonl" ) || warn "14B 评估失败"
[ -f "$RES/v2_14b_200.jsonl.summary.json" ] && cat "$RES/v2_14b_200.jsonl.summary.json"

step "4 合并成完整模型（约 28 GB，最吃内存）"
if [ -f "$MERGED/config.json" ]; then
  ok "合并模型已存在，跳过"
else
  python "$AMD/tools/merge_lora.py" --base "$EVAL_BASE" --adapter "$ADP" --out "$MERGED" \
    || warn "合并失败（看上面的提示；若底座是 4bit 可改 bf16 底座）"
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

step "6 释放磁盘：删除原始 bf16 底座"
if [ -f "$MERGED/config.json" ] && [ -d "$BASE" ]; then
  SZ=$(du -sh "$BASE" | cut -f1)
  rm -rf "$BASE"
  ok "已删除 $BASE（释放 $SZ），合并模型保留在 $MERGED"
else
  warn "合并模型不存在或底座不存在，不删任何东西"
fi
df -h /workspace | tail -1

step "7 打包"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"

step "8 完成"
ls -1 "$RES"/v2_14b*.json 2>/dev/null
echo "日志：$LOG"
