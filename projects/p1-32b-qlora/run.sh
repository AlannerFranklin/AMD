#!/usr/bin/env bash
# run.sh —— P1 的一键脚本：准备数据 → 20 步冒烟 → （确认后）正式训练
#
# 用法（实例里）：
#   export MODEL=/workspace/models/Qwen2.5-32B-Instruct   # 或 HF/魔搭 id
#   bash run.sh              # 冒烟 20 步
#   STEPS=-1 bash run.sh     # 正式训练（epochs=1）
#
# 设计原则：**先花 15 分钟证明能跑，再花几小时证明效果好。**
# 直接开正式训练然后 OOM，是最常见的烧积分方式。
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-}"
DATA="${DATA:-/workspace/data/sft.jsonl}"
OUT="${OUT:-/workspace/out/qlora}"
STEPS="${STEPS:-20}"
LIMIT="${LIMIT:-5000}"
DATASET="${DATASET:-m-a-p/COIG-CQIA}"
CONFIG="${CONFIG:-coig_pc}"          # COIG-CQIA 必须给子配置，否则 datasets 报 Config name is missing
DEVICE_MAP="${DEVICE_MAP:-single}"   # 加载卡住时改成 auto：DEVICE_MAP=auto bash run.sh
LOG_STEPS="${LOG_STEPS:-1}"          # 默认每步打一行 loss；嫌吵可设 5
MAXLEN="${MAXLEN:-2048}"             # 显存/速度紧张时降到 1024
FOUR_BIT="${FOUR_BIT:-1}"            # 1=QLoRA；0=BF16+LoRA（14B 这样跑快很多）

[ -z "$MODEL" ] && { echo "[fail] 请先 export MODEL=<模型目录或 id>"; exit 1; }
# 给了绝对路径但目录不存在 —— 最常见的原因是模型还没下载成功
case "$MODEL" in
  /*) [ -e "$MODEL" ] || {
        echo "[fail] 模型路径不存在：$MODEL"
        echo "       先下载：pip install -U modelscope"
        echo "               modelscope download --model Qwen/Qwen2.5-32B-Instruct --local_dir $MODEL"
        exit 1; } ;;
esac

echo "== 0/3 环境检查 =="
python - <<'PY'
import torch, sys
if not torch.cuda.is_available() or torch.version.hip is None:
    sys.exit("[fail] 不是 ROCm 版 torch，或看不到 GPU。重开实例，别 pip install torch。")
p = torch.cuda.get_device_properties(0)
print(f"  {p.name} | {getattr(p,'gcnArchName','?')} | {p.total_memory/1024**3:.1f} GB")
print(f"  torch {torch.__version__} | hip {torch.version.hip}")
PY
echo "  模型: $MODEL"

echo "== 磁盘检查 =="
df -h /workspace | tail -1
AVAIL_G=$(df -BG --output=avail /workspace 2>/dev/null | tail -1 | tr -dc '0-9')
AVAIL_G=${AVAIL_G:-0}
if [ "$AVAIL_G" -lt 8 ]; then
  echo "[fail] /workspace 只剩 ${AVAIL_G}G，小于 8G。训练会写满盘导致实例被干掉。先清："
  echo "       rm -f /workspace/swapfile        # 容器不给 swapon，这个文件只占空间"
  echo "       du -sh /workspace/* | sort -h    # 找出大头"
  exit 1
fi
if [ -f /workspace/swapfile ]; then
  echo "[warn] 发现 /workspace/swapfile，容器不允许 swapon，它纯占空间，建议：rm -f /workspace/swapfile"
fi

echo "== 1/3 数据 =="
if [ -f "$DATA" ]; then
  echo "  已有 $DATA（$(wc -l < "$DATA") 条），跳过准备"
else
  python prep_data.py --dataset "$DATASET" --config "$CONFIG" --limit "$LIMIT" --out "$DATA" || {
    echo "[warn] 下载失败。二选一："
    echo "       a) 换子集：CONFIG=wiki bash run.sh   （可选：coig_pc / wiki / zhihu / finance / segmentfault / douban / exam / logi_qa / xhs / wikihow / ruozhiba）"
    echo "       b) 用本地文件：python prep_data.py --local <文件路径> --out $DATA"
    exit 1
  }
fi
head -2 "$DATA"

echo "== 2/3 训练（${STEPS} 步）=="
LOG_DIR="${LOG_DIR:-/workspace/logs}"; mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/train-$(date +%Y%m%d-%H%M%S).log"
echo "  日志：$LOG_FILE"
echo "  另一个终端可以实时看：tail -f $LOG_FILE"
PYTHONUNBUFFERED=1 python train_qlora.py --model "$MODEL" --data "$DATA" --max_steps "$STEPS" --out "${OUT}-smoke" \
  --device_map "$DEVICE_MAP" --logging_steps "$LOG_STEPS" --max_length "$MAXLEN" --four_bit "$FOUR_BIT" 2>&1 | tee -a "$LOG_FILE"

if [ "$STEPS" -gt 0 ]; then
  echo
  echo "  冒烟通过。检查两件事再跑正式的："
  echo "    1) 打印的峰值显存离 48 GB 还有多少余量（<4 GB 要降 batch 或 max_length）"
  echo "    2) loss 有没有在动（不动通常是 lr 太小或数据格式错）"
  echo
  echo "  正式训练：STEPS=-1 bash run.sh"
  echo "  做完销毁：rcc instance delete --yes"
else
  echo "== 3/3 完成 =="
  echo "  适配器在 $OUT，run_meta.json 是这次的复现记录。"
  echo "  下一步：把 run_meta.json 抄进 docs/notes/，销毁实例。"
fi
