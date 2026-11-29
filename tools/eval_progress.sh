#!/usr/bin/env bash
# eval_progress.sh —— 看评估进度（存活 + 完成数 + 实时指标 + ETA）
#
# 用法：
#   bash tools/eval_progress.sh                                   # 默认看 glaive_ft_906
#   bash tools/eval_progress.sh /workspace/results/xxx.jsonl 906  # 指定文件与总题数
set -uo pipefail
F="${1:-/workspace/results/glaive_ft_906.jsonl}"
TOTAL="${2:-906}"

echo "=================================================================="
if pgrep -f eval_glaive >/dev/null; then
  echo "进程      在跑（pid $(pgrep -f eval_glaive | tr '\n' ' '))"
else
  echo "进程      已退出 —— 若行数 < $TOTAL，用同一条命令重跑即可续跑"
fi

if [ ! -f "$F" ]; then
  echo "结果文件  还不存在：$F"
  exit 1
fi

N=$(wc -l < "$F")
AGE=$(( $(date +%s) - $(stat -c %Y "$F") ))
echo "结果文件  $F"
echo "已完成    $N / $TOTAL  ($(( N * 100 / TOTAL ))%)"
echo "最近写入  ${AGE} 秒前  ( <120 秒 = 正常在跑 )"

python - "$F" "$N" "$TOTAL" <<'PY'
import json, sys, time
p, n, total = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = []
with open(p, encoding="utf-8") as f:
    for line in f:
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
m = len(rows) or 1
f = lambda k: sum(1 for r in rows if r.get(k)) / m
print("------------------------------------------------------------------")
print(f"  JSON 可解析  {f('parse'):.4f}")
print(f"  函数名准确   {f('name_ok'):.4f}")
print(f"  严格 schema  {f('strict_ok'):.4f}")
print(f"  端到端       {f('all_ok'):.4f}")
print(f"  语义正确     {f('sem_ok'):.4f}")
from collections import Counter
print("  形态        ", dict(Counter(r.get("kind", "?") for r in rows)))
PY
echo "=================================================================="
echo "续跑（进程不在时）："
echo "  nohup env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python eval_glaive.py \\"
echo "    --model /workspace/models/Qwen2.5-32B-bnb4bit \\"
echo "    --adapter /workspace/out/glaive-lora \\"
echo "    --data /workspace/data/glaive_test.jsonl \\"
echo "    --out $F > /workspace/logs/eval906.log 2>&1 &"
