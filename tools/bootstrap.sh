#!/usr/bin/env bash
# bootstrap.sh —— 每次开机第一件事。实例里的"包不保留"问题全在这里收口。
#
# 用法（在实例的 /workspace 下）：
#   bash /workspace/AMD/tools/bootstrap.sh
#   REPO=https://github.com/<you>/AMD.git bash bootstrap.sh      # 换仓库
#   NO_PULL=1 bash bootstrap.sh                                  # 只装依赖，不拉代码
#
# 设计要点：
#   * 绝不 pip install torch —— 会把镜像自带的 ROCm 版换掉，GPU 直接消失
#   * 代码走 Git，产物走 /workspace，包每次重装（镜像不保留 pip 安装）
#   * 失败就停（set -e），别让半装状态污染后面的实验
set -euo pipefail

REPO="${REPO:-https://github.com/AlannerFranklin/AMD.git}"
ROOT="${ROOT:-/workspace}"
SRC="$ROOT/AMD"

cyan() { printf '\033[36m%s\033[0m\n' "$*"; }
warn() { printf '\033[33m[warn] %s\033[0m\n' "$*"; }
die()  { printf '\033[31m[fail] %s\033[0m\n' "$*" >&2; exit 1; }

cyan "== 1/4 目录结构 =="
mkdir -p "$ROOT"/{results,models,logs,repos}
echo "  $ROOT/{results,models,logs,repos} 就绪"

cyan "== 2/4 代码 =="
if [ -d "$SRC/.git" ]; then
  if [ "${NO_PULL:-0}" = "1" ]; then
    echo "  跳过拉取（NO_PULL=1）"
  else
    git -C "$SRC" fetch --depth 1 origin 2>/dev/null || warn "fetch 失败，用本地版本继续"
    git -C "$SRC" pull --ff-only 2>/dev/null || warn "pull 失败（有本地改动？），继续"
  fi
else
  echo "  clone $REPO"
  git clone --depth 1 "$REPO" "$SRC" || die "clone 失败：外网可能不通，见 docs/01-playbook.md 的外部依赖探测"
fi

cyan "== 3/4 依赖 =="
REQ="$SRC/requirements.txt"
if [ -f "$REQ" ]; then
  if grep -qiE '^[[:space:]]*torch([=<>!~ ]|$)' "$REQ"; then
    die "requirements.txt 里出现了 torch！这会把镜像的 ROCm 版 PyTorch 换成 CUDA 版。请删掉那一行。"
  fi
  echo "  pip install -r requirements.txt（不含 torch）"
  python -m pip install -q --disable-pip-version-check -r "$REQ" || warn "部分依赖安装失败，检查网络"
else
  echo "  没有 requirements.txt，跳过"
fi

cyan "== 4/4 环境卡 =="
python - <<'PY'
import sys, platform
try:
    import torch
except Exception as e:
    sys.exit(f"[fail] import torch 失败: {e}\n重开一个实例，不要自己 pip install torch。")
print(f"  torch      {torch.__version__}")
print(f"  hip        {getattr(torch.version, 'hip', '(空 -> 这是 CUDA 版 torch！)')}")
print(f"  cuda可用   {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"  设备       {p.name}")
    print(f"  gfx        {getattr(p, 'gcnArchName', '?')}")
    print(f"  显存       {p.total_memory / 1024**3:.1f} GB")
    print(f"  WGP数      {p.multi_processor_count}（注意：rocminfo 报的 CU 数是它的 2 倍）")
else:
    print("  [warn] PyTorch 看不到 GPU —— 先解决这个，别往下做实验")
PY

echo
command -v hipcc >/dev/null && hipcc --version | head -2 || echo "  hipcc 不在 PATH（算子开发要它）"
echo
cyan "就绪。建议下一步："
echo "  python $SRC/tools/probe.py --quick     # 30 秒确认能跑"
echo "  python $SRC/tools/probe.py             # 正式基线，结果记进 docs/probe.md"
warn "记得停机：rcc instance delete --yes   （闲置照样扣积分）"
