#!/usr/bin/env bash
# run_day9.sh —— 只做「多轮能力」这一件事（跳过吞吐基准）
#
# 起因：2026-12-06 的 8 小时任务在阶段 A（并发吞吐）卡死 9 小时，GPU 进入坏状态。
# 吞吐基准在 4bit+adapter 上不可靠，且不是今天最值钱的东西，直接放弃。
#
# 阶段：
#   A. 构造多轮数据集（Glaive 里被单轮脚本过滤掉的那些）
#   B. 多轮基线：现有单轮 adapter 在多轮测试集上（200 题）
#   C. 单轮 + 多轮混合训练（14B，bs2，约 3.5 小时）
#   D. 双评估：单轮 200 + 多轮 200 + 宽容口径
#   E. 打包
#
# 用法：
#   nohup bash /workspace/AMD/projects/p3-structured/run_day9.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/day9-*.log | head -1)
set -uo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT=/workspace
AMD="$ROOT/AMD"
B14="$ROOT/models/Qwen2.5-14B-bnb4bit"
ADP_OLD="$ROOT/out/glaive-lora-14b"
ADP_MT="$ROOT/out/glaive-lora-14b-mt"
DATA="$ROOT/data_v2"
RES="$ROOT/results"
LOGDIR="$ROOT/logs"
mkdir -p "$RES" "$LOGDIR" "$ROOT/models"

LOG="$LOGDIR/day9-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1
step(){ printf '\n\033[36m=== %s  [%s] ===\033[0m\n' "$*" "$(date +%H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }
acc(){ python -c "import json;print('%.4f'%json.load(open('$1'))['strict_acc'])" 2>/dev/null || echo n/a; }

echo "日志：$LOG"
step "0 前置检查（torch 与 GPU 都必须是好的）"
python - <<'PY' || die "torch 不是 ROCm 版，重建实例"
import sys, torch
if torch.version.hip is None:
    print("hip=None"); sys.exit(1)
print("torch", torch.__version__, "| hip", torch.version.hip)
PY
python - <<'PY' || die "GPU 响应超时（可能已进入坏状态），建议重建实例"
import torch, sys
x = torch.ones(4096, device="cuda")
print("gpu probe:", x.sum().item())
PY
df -h /workspace | tail -1

if [ ! -f "$B14/config.json" ]; then
  step "0.5 下载 14B 4bit 底座"
  modelscope download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit --local_dir "$B14" || die "下载失败"
fi
if [ ! -f "$DATA/glaive_test.jsonl" ]; then
  mkdir -p "$DATA"
  ( cd "$AMD/projects/p3-structured" && python prep_glaive.py --limit 20000 \
      --out-train "$DATA/glaive_train.jsonl" --out-test "$DATA/glaive_test.jsonl" ) || die "单轮数据失败"
fi

step "A 构造多轮数据集"
if [ -f "$DATA/mt_test.jsonl" ]; then ok "已存在 mt_test $(wc -l < "$DATA/mt_test.jsonl") / mt_train $(wc -l < "$DATA/mt_train.jsonl")"; else
  python "$AMD/projects/p3-structured/make_multiturn_set.py" \
    --out-train "$DATA/mt_train.jsonl" --out-test "$DATA/mt_test.jsonl" || die "多轮构造失败"
fi

step "B 多轮基线（现有单轮 adapter，200 题）"
if [ -f "$ADP_OLD/adapter_model.safetensors" ]; then
  ( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
      --model "$B14" --adapter "$ADP_OLD" --data "$DATA/mt_test.jsonl" --limit 200 \
      --out "$RES/mt_base_200.jsonl" ) || warn "多轮基线失败"
  [ -f "$RES/mt_base_200.jsonl.summary.json" ] && cat "$RES/mt_base_200.jsonl.summary.json"
else
  warn "缺少 $ADP_OLD，跳过多轮基线（不影响训练）"
fi

step "C 混合数据训练（单轮 + 多轮），bs2"
MIX="$DATA/mix_train.jsonl"
[ -f "$MIX" ] || { cat "$DATA/glaive_train.jsonl" "$DATA/mt_train.jsonl" > "$MIX"; }
echo "混合训练集：$(wc -l < "$MIX") 条"
if [ -f "$ADP_MT/run_meta.json" ]; then ok "已存在，跳过训练"; else
  ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync \
      python train_qlora.py --model "$B14" --data "$MIX" --four_bit 1 \
        --batch 2 --accum 4 --max_length 1024 --epochs 1 \
        --logging_steps 20 --save_steps 0 --out "$ADP_MT" ) || die "混合训练失败"
fi
[ -f "$ADP_MT/run_meta.json" ] && cat "$ADP_MT/run_meta.json"

step "D1 混合 adapter：单轮 200 题"
( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
    --model "$B14" --adapter "$ADP_MT" --data "$DATA/glaive_test.jsonl" --limit 200 \
    --out "$RES/mt_mixed_single_200.jsonl" ) || warn "单轮评估失败"
[ -f "$RES/mt_mixed_single_200.jsonl.summary.json" ] && cat "$RES/mt_mixed_single_200.jsonl.summary.json"

step "D2 混合 adapter：多轮 200 题"
( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
    --model "$B14" --adapter "$ADP_MT" --data "$DATA/mt_test.jsonl" --limit 200 \
    --out "$RES/mt_mixed_mt_200.jsonl" ) || warn "多轮评估失败"
[ -f "$RES/mt_mixed_mt_200.jsonl.summary.json" ] && cat "$RES/mt_mixed_mt_200.jsonl.summary.json"

step "D3 宽容口径重算"
python "$AMD/tools/rescore_tolerant.py" \
  --results "$RES/mt_base_200.jsonl" "$RES/mt_mixed_single_200.jsonl" "$RES/mt_mixed_mt_200.jsonl" \
  --out "$RES/tolerant_day9.json" || warn "宽容重算失败"

step "E 汇总"
printf '\n%-40s %-10s\n' "配置" "严格 schema"
printf '%s\n' "--------------------------------------------------------"
for pair in "多轮基线（单轮adapter, 200）:$RES/mt_base_200.jsonl.summary.json" \
            "混合训练·单轮（200）:$RES/mt_mixed_single_200.jsonl.summary.json" \
            "混合训练·多轮（200）:$RES/mt_mixed_mt_200.jsonl.summary.json"; do
  n="${pair%%:*}"; p="${pair#*:}"
  if [ -f "$p" ]; then printf '%-40s %-10s\n' "$n" "$(acc "$p")"; else printf '%-40s %-10s\n' "$n" "缺失"; fi
done

step "F 打包"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"
ls -lh "$ROOT"/artifacts-*.tgz 2>/dev/null | tail -1
echo "[day9] 完成于 $(date +%F\ %H:%M:%S)"
