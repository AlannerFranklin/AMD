#!/usr/bin/env bash
# alive.sh —— 判断进程是"在算"还是"卡死"，不依赖任何进度条。
#
# 背景：这个容器里 py-spy 不可用（ptrace 被禁），tqdm 在非 TTY 下自动禁用，
# 所以"看进度条"永远判断不出来。可靠的信号只有 CPU 时间（/proc/<pid>/stat 的 utime）。
#
# 用法：
#   bash tools/alive.sh                 # 默认盯 train_qlora.py
#   bash tools/alive.sh python          # 盯任意进程名/命令行片段
#
# 判定：10 秒内 utime 涨 ~1000 ticks（1/100 秒）→ 一个核跑满 → 在算。
set -uo pipefail
pattern="${1:-train_qlora.py}"

pid=$(pgrep -f "$pattern" | head -1)
if [ -z "${pid:-}" ]; then
  echo "没有匹配 '$pattern' 的进程"
  exit 1
fi

read_utime() { awk '{print $14}' "/proc/$pid/stat" 2>/dev/null; }

u1=$(read_utime)
if [ -z "$u1" ]; then
  echo "进程 $pid 已退出"
  exit 1
fi
sleep 10
u2=$(read_utime)
if [ -z "$u2" ]; then
  echo "进程 $pid 在这 10 秒内退出（可能正常结束，也可能被 OOM 杀掉）"
  exit 1
fi

delta=$((u2 - u1))
echo "pid=$pid  10 秒内 CPU 时间 +${delta} ticks（= $((delta / 100)) 秒）"
if [ "$delta" -gt 700 ]; then
  echo "结论：在算（约 $((delta / 10))% 的单核占用）"
elif [ "$delta" -gt 50 ]; then
  echo "结论：有活动但不满核——可能在等 I/O 或收尾"
else
  echo "结论：几乎不动——可能卡死（等锁 / 等网络 / GPU hang）"
  echo "      进一步看：rocm-smi --showuse ; cat /proc/$pid/wchan"
fi
