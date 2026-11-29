#!/usr/bin/env bash
# artifacts.sh —— 每天开机"恢复现场"、关机前"打包带走"。
#
# 为什么要这个脚本：每天限 20 小时积分，实例一销毁全丢。
# 但**不要**把 19 GB 模型每天上传（上传远比重新下载慢）；只带走小体积的中间产物。
#
# 用法：
#   bash tools/artifacts.sh pack                     # 关机前：打包一天的所有产出
#   bash tools/artifacts.sh restore <tgz>            # 开机后：把产物放回 /workspace
#   bash tools/artifacts.sh pack --with-ckpt         # 需要续训时：把 checkpoint 也打进去（+600MB/个）
#   bash tools/artifacts.sh pack /path/to/out.tgz    # 指定输出路径
#
# pack 收进去的东西（体积都小，除了 checkpoint）：
#   data/glaive_*.jsonl                    训练/测试数据（10 MB，省得重新生成）
#   out/*/adapter_model.safetensors        适配器（约 270 MB，评估/部署要用）
#   out/*/adapter_config.json, run_meta.json
#   results/*.jsonl.summary.json           四口径指标
#   logs/pipeline-*.log                    全流程日志（关键行）
#   AMD/projects/**/results, AMD/docs/notes 结果与笔记
# **不收**：models/（19 GB，每天重下更快）
set -uo pipefail

ROOT="${ROOT:-/workspace}"
MODE="${1:-pack}"
shift || true

WITH_CKPT=0
OUT=""
for a in "$@"; do
  case "$a" in
    --with-ckpt) WITH_CKPT=1 ;;
    *) OUT="$a" ;;
  esac
done

say() { printf '\033[36m==> %s\033[0m\n' "$*"; }
ok()  { printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }

case "$MODE" in
  pack)
    OUT="${OUT:-$ROOT/artifacts-$(date +%m%d-%H%M).tgz}"
    say "打包产出到 $OUT"
    LIST=()
    for p in "$ROOT"/data/glaive_train.jsonl "$ROOT"/data/glaive_test.jsonl; do
      [ -f "$p" ] && LIST+=("${p#$ROOT/}")
    done
    for p in "$ROOT"/out/*/adapter_model.safetensors "$ROOT"/out/*/adapter_config.json \
             "$ROOT"/out/*/run_meta.json; do
      [ -f "$p" ] && LIST+=("${p#$ROOT/}")
    done
    for p in "$ROOT"/results/*.summary.json "$ROOT"/results/*.jsonl; do
      [ -f "$p" ] && LIST+=("${p#$ROOT/}")
    done
    [ -d "$ROOT/AMD/projects/p3-structured/results" ] && LIST+=("AMD/projects/p3-structured/results")
    [ -d "$ROOT/AMD/docs/notes" ] && LIST+=("AMD/docs/notes")
    if [ "$WITH_CKPT" = "1" ]; then
      for p in "$ROOT"/out/*/checkpoint-*; do [ -d "$p" ] && LIST+=("${p#$ROOT/}"); done
    fi
    if [ ${#LIST[@]} -eq 0 ]; then warn "没有可打包的文件"; exit 1; fi
    ( cd "$ROOT" && tar -czf "$OUT" "${LIST[@]}" ) || { warn "打包失败"; exit 1; }
    ok "已打包：$OUT ($(du -h "$OUT" | cut -f1))，共 ${#LIST[@]} 项"
    echo "    拷回本机：在 JupyterLab 文件浏览器右键下载，或 scp"
    echo "    下一天恢复：bash tools/artifacts.sh restore $OUT"
    [ "$WITH_CKPT" = "0" ] && warn "未包含 checkpoint（不能无损续训）。要续训请加 --with-ckpt"
    ;;

  restore)
    TGZ="${OUT:-}"
    [ -z "$TGZ" ] && { warn "用法：bash tools/artifacts.sh restore <tgz>"; exit 1; }
    [ -f "$TGZ" ] || { warn "找不到 $TGZ"; exit 1; }
    say "从 $TGZ 恢复现场"
    ( cd "$ROOT" && tar -xzf "$TGZ" ) || { warn "解包失败"; exit 1; }
    ok "已恢复到 $ROOT"
    echo "    数据：$(ls "$ROOT"/data/glaive_*.jsonl 2>/dev/null | wc -l) 个文件"
    echo "    适配器：$(ls -d "$ROOT"/out/*/ 2>/dev/null | wc -l) 个目录"
    echo "    checkpoint：$(ls -d "$ROOT"/out/*/checkpoint-* 2>/dev/null | wc -l) 个"
    echo
    echo "接着做："
    echo "  评估已有适配器："
    echo "    python projects/p3-structured/eval_glaive.py --model \$MODEL \\"
    echo "      --adapter $ROOT/out/<名字> --data $ROOT/data/glaive_test.jsonl --limit 100"
    echo "  续训（需要 --with-ckpt 打的包）："
    echo "    RESUME=1 nohup bash AMD/projects/p3-structured/run_all.sh >/dev/null 2>&1 &"
    ;;

  *)
    warn "未知模式：$MODE（用 pack 或 restore）"; exit 1 ;;
esac
