#!/usr/bin/env bash
# run_all.sh —— 一条命令跑完整条流程（无人值守）
#
# 用法（新实例开机后）：
#   bash /workspace/AMD/projects/p3-structured/run_all.sh
#
# 可调参数（环境变量）：
#   TRAIN_N=2000      训练样本数（默认 2000；全量 8156 约 8.7 小时，会撞自动销毁）
#   EVAL_N=100        评估题数（默认 100）
#   SKIP_TRAIN=1      只跑到基线为止（时间不够时用）
#   FORCE=1           忽略已有结果，全部重跑
#
# 阶段（每步都会写 /workspace/state.json，可断点续跑）：
#   0 preflight   磁盘/GPU/torch 自检
#   1 deps        装 python 依赖（不装 torch）
#   2 repo        建目录 + 校验仓库
#   3 model       下载 32B bnb-4bit（19 G，已存在则跳过）
#   4 data        Glaive 数据准备 + 审计（审计不过则终止）
#   5 baseline    基线评估（四口径）
#   6 train       微调（2000 条，1 epoch，约 2.1 小时）
#   7 eval-ft     微调后评估（同口径同题数）
#   8 report      生成对比报告 + 推到 Git
#
# 说明：全程日志在 /workspace/logs/pipeline-<时间>.log，可另开终端 tail -f。
set -uo pipefail

# ---------- 配置 ----------
REPO_URL="${REPO_URL:-https://github.com/AlannerFranklin/AMD.git}"
ROOT=/workspace
AMD="$ROOT/AMD"
MODEL_DIR="$ROOT/models/Qwen2.5-32B-bnb4bit"
DATA_TRAIN="$ROOT/data/glaive_train.jsonl"
DATA_TEST="$ROOT/data/glaive_test.jsonl"
RES="$ROOT/results"
LOGDIR="$ROOT/logs"
STATE="$ROOT/state.json"
TRAIN_N="${TRAIN_N:-2000}"
EVAL_N="${EVAL_N:-100}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SAVE_STEPS="${SAVE_STEPS:-200}"      # 每 N 步存 checkpoint（长跑必须）
RESUME="${RESUME:-0}"                # 1 = 从最新 checkpoint 续训
FORCE="${FORCE:-0}"
MODEL_ID="unsloth/Qwen2.5-32B-Instruct-bnb-4bit"

mkdir -p "$ROOT"/{models,data,logs,out,results} 2>/dev/null
TS=$(date +%Y%m%d-%H%M%S)
LOG="$LOGDIR/pipeline-$TS.log"
# 关键：不要用 tee。后台进程往 pty 写会被 SIGTTOU 挂起（页面关掉后 pty 消失），
# 一旦 tee 停止，管道写满，python 的 print 就会永久阻塞（2026-11-29 实际踩过）。
# 直接追加写入文件，彻底避开 pty。
exec >> "$LOG" 2>&1
echo "日志：$LOG"

say()  { printf '\n\033[36m==> %s\033[0m\n' "$*"; }
ok()   { printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn() { printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die()  { printf '\033[31m[fail] %s\033[0m\n' "$*"; printf '\n日志：%s\n' "$LOG"; exit 1; }

mark() { printf '{"stage":"%s","ts":"%s"}\n' "$1" "$(date -Iseconds)" >> "$STATE"; }
done_stage() {
  [ "$FORCE" = "1" ] && return 1
  grep -q "\"stage\":\"$1\"" "$STATE" 2>/dev/null
}

say "0/8 preflight"
echo "日志：$LOG"
df -h /workspace | tail -1
FREE_G=$(df -BG --output=avail /workspace 2>/dev/null | tail -1 | tr -dc '0-9'); FREE_G=${FREE_G:-0}
[ "$FREE_G" -lt 40 ] && die "/workspace 只剩 ${FREE_G}G（需要 ≥40G：模型 19G + 余量）"
python - <<'PY' || die "torch / GPU 自检失败：不是 ROCm 版或看不到 GPU。别 pip install torch，重开实例。"
import sys, torch
if not torch.cuda.is_available() or torch.version.hip is None:
    sys.exit(1)
p = torch.cuda.get_device_properties(0)
print(f"  GPU {p.name} | {getattr(p,'gcnArchName','?')} | {p.total_memory/1024**3:.1f} GB")
print(f"  torch {torch.__version__} | hip {torch.version.hip}")
PY
ok "preflight 通过"
mark preflight

say "1/8 deps"
python - <<'PY' || pip install -q --no-cache-dir peft accelerate datasets bitsandbytes trl modelscope
import importlib
for m in ("peft","accelerate","datasets","bitsandbytes","trl","modelscope"):
    importlib.import_module(m)
print("  依赖已齐")
PY
python -c "import torch;assert torch.version.hip, 'torch 被替换了'"; 
ok "依赖就绪（torch 仍是 ROCm 版）"
mark deps

say "2/8 repo"
if [ -d "$AMD/.git" ]; then
  ( cd "$AMD" && for i in 1 2 3; do git pull -q && break; sleep 4; done )
  ok "仓库已更新到 $(cd "$AMD" && git rev-parse --short HEAD)"
elif [ -f "$AMD/projects/p3-structured/run_all.sh" ]; then
  # 用 tar 包 / jsdelivr 方式拉过来的目录（没有 .git），直接用
  warn "目录存在但没有 .git（tar 包方式），跳过 git 操作"
elif [ ! -d "$AMD" ]; then
  for i in 1 2 3 4 5; do git clone -q "$REPO_URL" "$AMD" && break; sleep 5; done
fi
if [ -f "$AMD/projects/p3-structured/run_all.sh" ]; then
  ok "代码就绪（$( [ -d "$AMD/.git" ] && cd "$AMD" && git rev-parse --short HEAD || echo 'tar 包' )）"
else
  die "仓库里找不到 projects/p3-structured/run_all.sh，代码没拉全"
fi
mark repo

say "3/8 model"
if [ -f "$MODEL_DIR/config.json" ] && [ "$(ls "$MODEL_DIR"/*.safetensors 2>/dev/null | wc -l)" -ge 1 ]; then
  ok "模型已存在：$(du -sh "$MODEL_DIR" | cut -f1)"
else
  modelscope download --model "$MODEL_ID" --local_dir "$MODEL_DIR" || \
    { rm -rf "$MODEL_DIR"; die "模型下载失败（网络/磁盘）"; }
  [ -f "$MODEL_DIR/config.json" ] || die "模型目录不完整"
  ok "模型就绪：$(du -sh "$MODEL_DIR" | cut -f1)"
fi
mark model

say "4/8 data + audit"
if [ -f "$DATA_TRAIN" ] && [ -f "$DATA_TEST" ] && [ "$(wc -l < "$DATA_TRAIN")" -gt 500 ]; then
  ok "数据已存在：train $(wc -l < "$DATA_TRAIN") / test $(wc -l < "$DATA_TEST")"
else
  ( cd "$AMD/projects/p3-structured" && \
    python prep_glaive.py --limit 20000 --out-train "$DATA_TRAIN" --out-test "$DATA_TEST" ) \
    || die "数据准备失败"
fi
NTRAIN=$(wc -l < "$DATA_TRAIN")
[ "$NTRAIN" -ge 300 ] || die "训练集只有 $NTRAIN 条（<300），加大 --limit 再跑"
python "$AMD/tools/audit_dataset.py" --data "$DATA_TRAIN" --show 2 > "$LOGDIR/audit-$TS.log" 2>&1
if grep -q "不建议直接拿这份数据做 SFT" "$LOGDIR/audit-$TS.log"; then
  cat "$LOGDIR/audit-$TS.log"
  die "数据审计未通过（见上），终止。审计全量日志：$LOGDIR/audit-$TS.log"
fi
grep -E "^\[OK\]|样本数|中位数" "$LOGDIR/audit-$TS.log"
ok "数据审计通过"
mark data

say "5/8 baseline eval（$EVAL_N 题）"
BASE_OUT="$RES/glaive_base_100.jsonl"
if [ -f "$BASE_OUT.summary.json" ] && done_stage eval_base; then
  ok "基线已有结果，跳过"
else
  ( cd "$AMD/projects/p3-structured" && \
    timeout 3600 python eval_glaive.py --model "$MODEL_DIR" --data "$DATA_TEST" \
      --limit "$EVAL_N" --out "$BASE_OUT" ) || warn "基线评估超时或失败，继续（后面报告会标注）"
  mark eval_base
fi
[ -f "$BASE_OUT.summary.json" ] && cat "$BASE_OUT.summary.json"
ok "基线完成"

if [ "$SKIP_TRAIN" = "1" ]; then
  say "SKIP_TRAIN=1，到此结束"
  echo "结果：$BASE_OUT"
  exit 0
fi

say "6/8 train（前 $TRAIN_N 条，1 epoch）"
SUB="$ROOT/data/glaive_train_sub.jsonl"
head -n "$TRAIN_N" "$DATA_TRAIN" > "$SUB"
STEPS=$(( (TRAIN_N + 7) / 8 ))
ETA_MIN=$(( STEPS * 31 / 60 ))
echo "  训练样本 $TRAIN_N，有效 batch 8 → 约 $STEPS 步 × 31 秒 ≈ $(( ETA_MIN / 60 ))h$(( ETA_MIN % 60 ))m"
echo "  checkpoint：每 $SAVE_STEPS 步存一次（保留最近 2 个）；RESUME=$RESUME"
if [ "$ETA_MIN" -gt 540 ]; then
  warn "预计超过 9 小时：请确认实例自动销毁时间 ≥12 小时，否则会被回收"
fi
OUTDIR="$ROOT/out/glaive-lora"
if [ -f "$OUTDIR/run_meta.json" ] && done_stage train; then
  ok "训练已完成，跳过（FORCE=1 可重跑）"
elif [ -d "$OUTDIR" ] && [ "$(ls -d "$OUTDIR"/checkpoint-* 2>/dev/null | wc -l)" -gt 0 ]; then
  warn "发现 $(ls -d "$OUTDIR"/checkpoint-* | wc -l) 个 checkpoint，自动续训"
  RESUME=1
else
  ( cd "$AMD/projects/p1-32b-qlora" && \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LOAD_WORKERS=sync \
    timeout 46800 python train_qlora.py \
      --model "$MODEL_DIR" --data "$SUB" --max_length 1024 \
      --epochs 1 --logging_steps 10 --save_steps "$SAVE_STEPS" --resume "$RESUME" \
      --out "$OUTDIR" ) \
    || die "训练失败。若已有 checkpoint，可 RESUME=1 重跑本脚本续训（结果目录：$OUTDIR）"
  mark train
fi
[ -f "$OUTDIR/run_meta.json" ] && cat "$OUTDIR/run_meta.json"
ok "训练完成"

say "7/8 eval-ft（同 $EVAL_N 题）"
FT_OUT="$RES/glaive_ft_100.jsonl"
( cd "$AMD/projects/p3-structured" && \
  timeout 3600 python eval_glaive.py --model "$MODEL_DIR" --adapter "$OUTDIR" \
    --data "$DATA_TEST" --limit "$EVAL_N" --out "$FT_OUT" ) || warn "微调后评估失败"
mark eval_ft
ok "微调后评估完成"

say "8/8 report"
( cd "$AMD/projects/p3-structured" && \
  python "$AMD/tools/make_report.py" --base "$BASE_OUT.summary.json" --ft "$FT_OUT.summary.json" \
    --meta "$OUTDIR/run_meta.json" --out "$AMD/docs/notes/REPORT-$(date +%m%d).md" ) \
  || warn "报告生成失败（结果文件仍在 $RES）"

# 把结果与训练记录落到仓库，避免实例销毁后丢失
mkdir -p "$AMD/projects/p3-structured/results" "$AMD/projects/p3-structured/meta"
cp "$RES"/glaive_*.summary.json "$AMD/projects/p3-structured/results/" 2>/dev/null
cp "$OUTDIR/run_meta.json" "$AMD/projects/p3-structured/meta/" 2>/dev/null
# 尝试提交并推送（实例上通常没有 GitHub 凭据，push 会失败——所以必须优雅降级）
if [ -d "$AMD/.git" ]; then
  ( cd "$AMD" && git add -A && \
    git -c user.name="${GIT_NAME:-runner}" -c user.email="${GIT_MAIL:-runner@local}" \
      commit -q -m "pipeline 结果：$(date +%m%d-%H%M) base vs ft（$EVAL_N 题）" 2>/dev/null
    GIT_TERMINAL_PROMPT=0 timeout 120 git push -q 2>/dev/null && echo "[OK] 已推送 Git" \
      || warn "推 Git 失败（实例无 GitHub 凭据，正常）。结果已打包，见下一步。" )
fi

# 无论如何都打一个 tar 包，保证能从实例拷出来
TAR="/workspace/glaive-results-$(date +%m%d-%H%M).tgz"
tar -czf "$TAR" \
  "$AMD"/docs/notes/REPORT-*.md \
  "$AMD"/projects/p3-structured/results \
  "$AMD"/projects/p3-structured/meta \
  "$OUTDIR"/run_meta.json "$OUTDIR"/adapter_config.json \
  "$RES"/glaive_*.summary.json \
  "$LOG" 2>/dev/null
echo "[OK] 结果包：$TAR ($(du -h "$TAR" 2>/dev/null | cut -f1))"
echo "     拷回本机：scp -P <port> root@<host>:$TAR ."

say "全部完成"
echo "日志      $LOG"
echo "基线      $BASE_OUT.summary.json"
echo "微调后    $FT_OUT.summary.json"
echo "报告      $AMD/docs/notes/REPORT-$(date +%m%d).md"
echo
echo "提醒：产物已尝试推 Git；确认后请销毁实例（闲置照扣积分）。"
