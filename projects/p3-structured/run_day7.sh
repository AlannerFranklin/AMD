#!/usr/bin/env bash
# run_day7.sh —— 并发吞吐基准（不装 vLLM，纯 transformers batch 推理）
#
# 为什么不用 vLLM：pip 版 vllm 会装 CUDA 版 torch，把镜像里的 ROCm torch 换掉，
# 整台机器就废了（2026-12-06 实际踩过，只能重建实例）。
#
# 本脚本回答的核心问题：**一张 48 GB 卡能扛多少并发？**
#   单流延迟 → 已有数据（12.11 tok/s）
#   并发吞吐 → batch=1/2/4/8 的总 tokens/s 怎么涨
#
# 用法：
#   nohup bash /workspace/AMD/projects/p3-structured/run_day7.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/day7-*.log | head -1)
set -uo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT=/workspace
AMD="$ROOT/AMD"
B14="$ROOT/models/Qwen2.5-14B-bnb4bit"
ADP="$ROOT/out/glaive-lora-14b"
DATA="$ROOT/data_v2"
RES="$ROOT/results"
LOGDIR="$ROOT/logs"
mkdir -p "$RES" "$LOGDIR" "$ROOT/models"

LOG="$LOGDIR/day7-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1
step(){ printf '\n\033[36m=== %s  [%s] ===\033[0m\n' "$*" "$(date +%H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }

echo "日志：$LOG"
step "0 前置检查（torch 必须是 ROCm 版）"
python - <<'PY' || die "torch 不是 ROCm 版，先重建实例"
import sys, torch
if torch.version.hip is None:
    print("torch", torch.__version__, "hip=None -> 坏"); sys.exit(1)
print("torch", torch.__version__, "| hip", torch.version.hip)
PY
df -h /workspace | tail -1

step "1 确认数据与 adapter"
[ -f "$DATA/glaive_test.jsonl" ] || {
  mkdir -p "$DATA"
  ( cd "$AMD/projects/p3-structured" && python prep_glaive.py --limit 20000 \
      --out-train "$DATA/glaive_train.jsonl" --out-test "$DATA/glaive_test.jsonl" ) || die "数据准备失败"
}
[ -f "$ADP/adapter_model.safetensors" ] || warn "缺少 $ADP（吞吐测试可以不用 adapter，但会更慢）"

step "2 下载 14B 4bit 底座（8.4 GB）"
if [ -f "$B14/config.json" ]; then ok "已存在：$(du -sh "$B14" | cut -f1)"; else
  modelscope download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit --local_dir "$B14" || die "下载失败"
fi

step "3 并发吞吐：batch = 1 / 2 / 4 / 8（每条最多 64 token）"
ADPARGS=()
[ -f "$ADP/adapter_model.safetensors" ] && ADPARGS=(--adapter "$ADP")
for B in 1 2 4 8; do
  step "  batch=$B"
  python "$AMD/tools/bench_infer.py" --model "$B14" "${ADPARGS[@]}" \
    --data "$DATA/glaive_test.jsonl" --n 16 --batch "$B" --max_new_tokens 64 \
    --tag "14B-4bit+adapter bs$B" || warn "batch=$B 失败（可能 OOM）"
done

step "4 汇总（从日志里抽）"
tr '\r' '\n' < "$LOG" | grep -E "^tag|^平均单批延迟|^吞吐|^峰值显存" | tail -24

step "5 打包"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"
ls -lh "$ROOT"/artifacts-*.tgz 2>/dev/null | tail -1
echo "[day7] 完成于 $(date +%F\ %H:%M:%S)"
