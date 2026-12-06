#!/usr/bin/env bash
# run_day8.sh —— 8 小时多任务：并发吞吐 → 多轮能力 → 多轮增量训练 → 双口径评估
#
# 阶段：
#   A. 并发吞吐基准（batch 1/2/4，约 40 分钟）
#   B. 构造多轮数据集 + 用现有 adapter 测多轮基线（约 1 小时）—— 这是从没测过的维度
#   C. 单轮 + 多轮混合数据训练 14B（bs2，约 3.2 小时）
#   D. 评估：单轮 200 + 多轮 200（约 1 小时）
#   E. 汇总 + 打包（10 分钟）
#
# 依赖：/workspace/out/glaive-lora-14b（adapter）、data_v2 数据；本脚本会自己下 14B 底座。
# 用法：
#   nohup bash /workspace/AMD/projects/p3-structured/run_day8.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/day8-*.log | head -1)
set -uo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

ROOT=/workspace
AMD="$ROOT/AMD"
B14="$ROOT/models/Qwen2.5-14B-bnb4bit"
ADP_OLD="$ROOT/out/glaive-lora-14b"        # 已有的单轮 adapter
ADP_MT="$ROOT/out/glaive-lora-14b-mt"      # 本次训练的混合 adapter
DATA="$ROOT/data_v2"
RES="$ROOT/results"
LOGDIR="$ROOT/logs"
mkdir -p "$RES" "$LOGDIR" "$ROOT/models"

LOG="$LOGDIR/day8-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1
step(){ printf '\n\033[36m=== %s  [%s] ===\033[0m\n' "$*" "$(date +%H:%M:%S)"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die(){ printf '\033[31m[fail] %s\033[0m\n' "$*"; exit 1; }
acc(){ python -c "import json;print('%.4f'%json.load(open('$1'))['strict_acc'])" 2>/dev/null || echo n/a; }

echo "日志：$LOG"
step "0 前置检查"
python - <<'PY' || die "torch 不是 ROCm 版（pip 装包可能换掉了），请重建实例"
import sys, torch
if torch.version.hip is None:
    print("hip=None -> 坏"); sys.exit(1)
print("torch", torch.__version__, "| hip", torch.version.hip)
PY
df -h /workspace | tail -1

# 数据（单轮）
if [ ! -f "$DATA/glaive_test.jsonl" ]; then
  mkdir -p "$DATA"
  ( cd "$AMD/projects/p3-structured" && python prep_glaive.py --limit 20000 \
      --out-train "$DATA/glaive_train.jsonl" --out-test "$DATA/glaive_test.jsonl" ) || die "单轮数据准备失败"
fi

# 14B 底座
if [ ! -f "$B14/config.json" ]; then
  step "0.5 下载 14B 4bit 底座（8.4 GB）"
  modelscope download --model unsloth/Qwen2.5-14B-Instruct-bnb-4bit --local_dir "$B14" || die "下载失败"
fi

# ---------- A. 并发吞吐 ----------
step "A 并发吞吐：batch = 1 / 2 / 4（每条 64 token）"
ADPARGS=()
[ -f "$ADP_OLD/adapter_model.safetensors" ] && ADPARGS=(--adapter "$ADP_OLD")
for B in 1 2 4; do
  step "  A batch=$B"
  python "$AMD/tools/bench_infer.py" --model "$B14" "${ADPARGS[@]}" \
    --data "$DATA/glaive_test.jsonl" --n 16 --batch "$B" --max_new_tokens 64 \
    --tag "14B-4bit bs$B" || warn "batch=$B 失败（可能 OOM）"
done

# ---------- B. 多轮数据集 ----------
step "B1 构造多轮数据集"
if [ -f "$DATA/mt_test.jsonl" ]; then ok "已存在：$(wc -l < "$DATA/mt_test.jsonl") 条测试 / $(wc -l < "$DATA/mt_train.jsonl") 条训练"; else
  python "$AMD/projects/p3-structured/make_multiturn_set.py" \
    --out-train "$DATA/mt_train.jsonl" --out-test "$DATA/mt_test.jsonl" || die "多轮数据构造失败"
fi

step "B2 多轮基线：现有单轮 adapter 在多轮测试集上"
if [ -f "$ADP_OLD/adapter_model.safetensors" ]; then
  ( cd "$AMD/projects/p3-structured" && python eval_glaive.py \
      --model "$B14" --adapter "$ADP_OLD" --data "$DATA/mt_test.jsonl" --limit 200 \
      --out "$RES/mt_base_200.jsonl" ) || warn "多轮基线评估失败"
  [ -f "$RES/mt_base_200.jsonl.summary.json" ] && cat "$RES/mt_base_200.jsonl.summary.json"
else
  warn "没有单轮 adapter，跳过多轮基线"
fi

# ---------- C. 混合训练 ----------
step "C 混合数据训练（单轮 8152 + 多轮全部），bs2"
MIX="$DATA/mix_train.jsonl"
if [ ! -f "$MIX" ]; then
  cat "$DATA/glaive_train.jsonl" "$DATA/mt_train.jsonl" > "$MIX"
  ok "混合训练集：$(wc -l < "$MIX") 条（单轮 $(wc -l < "$DATA/glaive_train.jsonl") + 多轮 $(wc -l < "$DATA/mt_train.jsonl")）"
fi
if [ -f "$ADP_MT/run_meta.json" ]; then
  ok "混合 adapter 已存在，跳过训练"
else
  ( cd "$AMD/projects/p1-32b-qlora" && LOAD_WORKERS=sync \
      python train_qlora.py --model "$B14" --data "$MIX" --four_bit 1 \
        --batch 2 --accum 4 --max_length 1024 --epochs 1 \
        --logging_steps 20 --save_steps 0 --out "$ADP_MT" ) || die "混合训练失败"
fi
[ -f "$ADP_MT/run_meta.json" ] && cat "$ADP_MT/run_meta.json"

# ---------- D. 双评估 ----------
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

step "D3 宽容口径重算（约定不一致的 gold 需要它）"
python "$AMD/tools/rescore_tolerant.py" \
  --results "$RES/mt_base_200.jsonl" "$RES/mt_mixed_single_200.jsonl" "$RES/mt_mixed_mt_200.jsonl" \
  --out "$RES/tolerant_day8.json" || warn "宽容口径重算失败"

step "E 汇总"
printf '\n%-38s %-10s\n' "配置" "严格 schema"
printf '%s\n' "------------------------------------------------------"
for pair in "单轮基线(adapter-14b, 200):$RES/mt_mixed_single_200.jsonl.summary.json" \
            "多轮基线(单轮adapter, 200):$RES/mt_base_200.jsonl.summary.json" \
            "多轮·混合训练(200):$RES/mt_mixed_mt_200.jsonl.summary.json"; do
  n="${pair%%:*}"; p="${pair#*:}"
  [ -f "$p" ] && printf '%-38s %-10s\n' "$n" "$(acc "$p")" || printf '%-38s %-10s\n' "$n" "缺失"
done

step "F 打包"
bash "$AMD/tools/artifacts.sh" pack || warn "打包失败"
ls -lh "$ROOT"/artifacts-*.tgz 2>/dev/null | tail -1
echo "[day8] 完成于 $(date +%F\ %H:%M:%S)"
