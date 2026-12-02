#!/usr/bin/env bash
# run_chain.sh —— 一天的总排程：day2（clean 906 + 吞吐基准）→ day3（14B bf16 全链路）
#
# 顺序执行，前一个跑完才启动下一个；任一步失败不会中断后续（各脚本内部已做容错）。
#
# 用法（实例上，一条命令）：
#   nohup bash /workspace/AMD/projects/p3-structured/run_chain.sh > /dev/null 2>&1 &
#   tail -f $(ls -t /workspace/logs/chain-*.log | head -1)
set -uo pipefail
ROOT=/workspace
AMD="$ROOT/AMD"
LOGDIR="$ROOT/logs"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/chain-$(date +%m%d-%H%M).log"
exec >> "$LOG" 2>&1

say(){ printf '\n\033[35m##### %s  [%s] #####\033[0m\n' "$*" "$(date +%H:%M:%S)"; }

say "阶段 A：clean adapter 906 全量评估 + 吞吐微基准"
bash "$AMD/projects/p3-structured/run_day2.sh"
echo "[chain] day2 退出码 $?"

say "阶段 B：14B bf16 全链路（训练 → 评估 → 合并 → 验证）"
bash "$AMD/projects/p3-structured/run_day3.sh"
echo "[chain] day3 退出码 $?"

say "总排程结束，最终打包"
bash "$AMD/tools/artifacts.sh" pack || echo "[chain] 打包失败"
ls -lh "$ROOT"/artifacts-*.tgz 2>/dev/null
df -h /workspace | tail -1
echo "[chain] 完成于 $(date +%F\ %H:%M:%S)"
