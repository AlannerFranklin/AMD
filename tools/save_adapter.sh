#!/usr/bin/env bash
# save_adapter.sh —— 把训练好的 LoRA 适配器"归档成可复现的资产"。
#
# 为什么需要它：adapter 一旦丢了就要重训 8 小时。而 adapter 单独存在也没用——
# 它依赖**确切的底座模型**和**确切的 LoRA 配置**。这个脚本把三样东西绑在一起：
#   1. adapter 权重 + 配置文件（打包）
#   2. 底座模型标识（modelscope/HF id，可复现）
#   3. 校验和 + 评估结果（证明这确实是产出那个数字的权重）
#
# 用法：
#   bash tools/save_adapter.sh /workspace/out/glaive-lora
#   bash tools/save_adapter.sh /workspace/out/glaive-lora --base unsloth/Qwen2.5-32B-Instruct-bnb-4bit
set -uo pipefail

ADIR="${1:-}"
shift || true
BASE_ID="unsloth/Qwen2.5-32B-Instruct-bnb-4bit"
OUTDIR=""
for a in "$@"; do
  case "$a" in
    --base) shift; BASE_ID="${1:-$BASE_ID}" ;;
    *) OUTDIR="$a" ;;
  esac
done

say(){ printf '\033[36m==> %s\033[0m\n' "$*"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }

[ -z "$ADIR" ] && { warn "用法：bash tools/save_adapter.sh <adapter目录> [--base <底座id>]"; exit 1; }
[ -d "$ADIR" ] || { warn "目录不存在：$ADIR"; exit 1; }
ADIR="${ADIR%/}"
NAME=$(basename "$ADIR")
OUTDIR="${OUTDIR:-/workspace/artifacts}"
mkdir -p "$OUTDIR"

say "归档适配器 $NAME"
# 必需文件
for f in adapter_model.safetensors adapter_config.json; do
  [ -f "$ADIR/$f" ] || { warn "缺少 $f —— 这不是完整的适配器目录"; exit 1; }
done

SIZE=$(du -h "$ADIR/adapter_model.safetensors" | cut -f1)
SHA=$(sha256sum "$ADIR/adapter_model.safetensors" | cut -d' ' -f1)
CFG_SHA=$(sha256sum "$ADIR/adapter_config.json" | cut -d' ' -f1)
ok "权重 $SIZE  sha256=$SHA"

# 采集可复现信息
META="$ADIR/run_meta.json"
LORA_R=$(python -c "import json;print(json.load(open('$ADIR/adapter_config.json')).get('r','?'))" 2>/dev/null || echo "?")
LORA_ALPHA=$(python -c "import json;print(json.load(open('$ADIR/adapter_config.json')).get('lora_alpha','?'))" 2>/dev/null || echo "?")
TARGETS=$(python -c "import json;print(','.join(json.load(open('$ADIR/adapter_config.json')).get('target_modules') or []))" 2>/dev/null || echo "?")

MANIFEST="$OUTDIR/$NAME.manifest.json"
cat > "$MANIFEST" <<EOF
{
  "adapter_name": "$NAME",
  "created": "$(date -Iseconds)",
  "base_model": "$BASE_ID",
  "base_model_note": "底座必须与此 id 完全一致，否则权重不匹配；这是可复现的关键",
  "lora": {"r": $LORA_R, "lora_alpha": $LORA_ALPHA, "target_modules": "$TARGETS"},
  "files": {
    "adapter_model.safetensors": {"size": "$SIZE", "sha256": "$SHA"},
    "adapter_config.json": {"sha256": "$CFG_SHA"}
  },
  "run_meta": "$( [ -f "$META" ] && python -c "import json;print(json.dumps(json.load(open('$META')),ensure_ascii=False))" 2>/dev/null || echo '{}' )"
}
EOF
ok "清单 $MANIFEST"

TAR="$OUTDIR/$NAME-adapter-$(date +%m%d).tgz"
tar -czf "$TAR" -C "$(dirname "$ADIR")" "$NAME" >/dev/null 2>&1
ok "打包 $TAR ($(du -h "$TAR" | cut -f1))"

echo
echo "=========== 归档完成，请立刻做这两件事 ==========="
echo "1) 下载到本机（JupyterLab 右键 / scp）："
echo "     $TAR"
echo "     $MANIFEST"
echo "2) 建议再存一份到 ModelScope（国内快、可长期）："
echo "     pip install -U modelscope && modelscope login --token <token>"
echo "     modelscope upload <你的用户名>/<仓库名> $TAR --repo-type model"
echo
echo "恢复方法（下一天完整复现）："
echo "  modelscope download --model $BASE_ID --local_dir /workspace/models/Qwen2.5-32B-bnb4bit"
echo "  tar -xzf $NAME-adapter-*.tgz -C /workspace/out"
echo "  # 校验：sha256sum /workspace/out/$NAME/adapter_model.safetensors  应为 $SHA"
echo "  python /workspace/AMD/projects/p3-structured/eval_glaive.py \\"
echo "    --model /workspace/models/Qwen2.5-32B-bnb4bit --adapter /workspace/out/$NAME \\"
echo "    --data /workspace/data/glaive_test.jsonl --limit 100"
