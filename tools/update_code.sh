#!/usr/bin/env bash
# update_code.sh —— 实例上更新代码的标准动作（解决三种常见失败）
#
# 为什么需要它：2026-11-29 两次 git pull 失败——
#   ① GitHub 直连不通 → 必须走 gh-proxy.org 代理
#   ② 实例本地有提交，和远端分叉 → 报 "Need to specify how to reconcile"
#   ③ 实例上没有 GitHub 凭据 → push 永远失败（不是 bug，别修）
#
# 这个脚本固定做：设代理 remote → fetch → 暂存本地改动 → 硬重置到 origin/main → 校验关键文件
#
# 用法：bash /workspace/AMD/tools/update_code.sh
set -uo pipefail

REPO="${1:-/workspace/AMD}"
PROXY_REMOTE="https://gh-proxy.org/https://github.com/AlannerFranklin/AMD.git"

say(){ printf '\033[36m==> %s\033[0m\n' "$*"; }
ok(){ printf '\033[32m[OK] %s\033[0m\n' "$*"; }
warn(){ printf '\033[33m[warn] %s\033[0m\n' "$*"; }

[ -d "$REPO/.git" ] || { warn "$REPO 不是 git 仓库"; exit 1; }
cd "$REPO" || exit 1

say "1 设置代理 remote"
git remote set-url origin "$PROXY_REMOTE" && ok "origin -> gh-proxy.org"

say "2 暂存本地改动（避免分叉报错）"
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
  git stash push -u -m "auto-stash-$(date +%H%M%S)" >/dev/null 2>&1 && ok "已 stash（要恢复：git stash pop）"
else
  ok "工作树干净"
fi

say "3 拉取"
git fetch origin || { warn "fetch 失败：检查网络 / 代理"; exit 1; }

say "4 硬重置到远端"
git reset --hard origin/main >/dev/null 2>&1 || { warn "reset 失败"; exit 1; }
ok "现在在 $(git log --oneline -1)"

say "5 校验关键文件"
MISS=0
for f in tools/save_adapter.sh tools/artifacts.sh tools/update_code.sh \
         projects/p3-structured/eval_glaive.py \
         projects/p3-structured/make_hard_subset.py \
         projects/p3-structured/run_today.sh \
         projects/p1-32b-qlora/train_qlora.py; do
  if [ -f "$f" ]; then printf '  [OK] %s\n' "$f"; else printf '  \033[31m[MISS]\033[0m %s\n' "$f"; MISS=1; fi
done
# 关键功能校验
grep -q "FCALL_RE" projects/p3-structured/prep_glaive.py && echo "  [OK] prep_glaive 含单引号修复" || { echo "  [MISS] prep_glaive 是旧版"; MISS=1; }
grep -q "续跑" projects/p3-structured/eval_glaive.py && echo "  [OK] eval_glaive 含断点续跑" || { echo "  [MISS] eval_glaive 是旧版"; MISS=1; }
grep -q "exec >>" projects/p3-structured/run_all.sh && echo "  [OK] run_all 已去掉 tee" || { echo "  [MISS] run_all 仍是 tee 版本"; MISS=1; }

echo
if [ "$MISS" = "0" ]; then ok "代码已是最新，可以开始跑实验"; else warn "有文件缺失或版本过旧，检查上一步的网络"; fi
echo "提示：实例上没有 GitHub 凭据，push 一定会失败——结果用 tools/artifacts.sh 打包带出。"
say "6 torch 保护检查（防止 pip 装包把 ROCm torch 换掉）"
python - <<'PY'
import sys, torch
if torch.version.hip is None:
    print("  [fail] torch 不是 ROCm 版！当前：", torch.__version__)
    print("         常见原因：pip install vllm / 新版 accelerate 会顺手装 CUDA 版 torch")
    print("         处理：销毁实例重建（镜像里的 ROCm torch 是定制构建，装不回来）")
    sys.exit(1)
print(f"  [OK] torch {torch.__version__} | hip {torch.version.hip}")
PY
[ $? -ne 0 ] && warn "torch 已损坏，建议重建实例"