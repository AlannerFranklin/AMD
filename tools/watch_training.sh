#!/usr/bin/env bash
# watch_training.sh —— 在"另一个终端"里看训练进度。
#
# 用法：
#   bash tools/watch_training.sh              # 跟随最新的日志
#   bash tools/watch_training.sh /workspace/logs
#
# 前提：训练用 projects/p1-32b-qlora/run.sh 启动（它会把输出 tee 到 /workspace/logs/train-*.log）。
set -uo pipefail
LOG_DIR="${1:-/workspace/logs}"
mkdir -p "$LOG_DIR"

latest=$(ls -t "$LOG_DIR"/train-*.log 2>/dev/null | head -1)
if [ -z "${latest:-}" ]; then
  echo "还没有日志。先启动训练："
  echo "  cd /workspace/AMD/projects/p1-32b-qlora && LOG_STEPS=1 bash run.sh"
  exit 1
fi

echo "跟随日志：$latest"
echo "（Ctrl-C 退出；每步一行 loss，第一行通常在几分钟后出现）"
echo "------------------------------------------------------------------"
tail -f "$latest"
