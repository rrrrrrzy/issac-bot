#!/usr/bin/env bash
# M1 验收一键执行脚本：
# 1. 运行离线单元测试 (pytest)
# 2. 在无头离线 Steam + DISPLAY=:99 + 本地高速 ABP_HOME 下运行 M1 真机闭环 demo 与跨进程重放校验
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ISSAC_BASE=$(cd "$REPO_ROOT/.." && pwd)
PYTHON="$REPO_ROOT/.venv/bin/python"
SHARED_ABP_HOME="${SHARED_ABP_HOME:-$ISSAC_BASE/isaac-abplus}"
LOCAL_ABP_HOME="${LOCAL_ABP_HOME:-/tmp/isaac-abplus}"

echo "[run_m1] === Step 1/2: 运行 M1 离线单元测试 (pytest) ==="
PYTHONPATH="$REPO_ROOT/src" "$PYTHON" -m pytest -v "$REPO_ROOT/tests"

if ! pgrep -u ubuntu -x steam >/dev/null 2>&1; then
  echo "[run_m1] 未检测到运行中的桌面版 Steam 客户端 (ubuntu 用户)。请先运行 bash scripts/steam_desktop.sh start" >&2
  exit 3
fi

mkdir -p "$LOCAL_ABP_HOME/instances" "$REPO_ROOT/runs/m1_demo" /run/user/1000
ln -sfn "$SHARED_ABP_HOME/runtime" "$LOCAL_ABP_HOME/runtime"
ln -sfn "$SHARED_ABP_HOME/tools" "$LOCAL_ABP_HOME/tools"
chown -R ubuntu:ubuntu "$LOCAL_ABP_HOME" "$REPO_ROOT/runs" /run/user/1000

echo "[run_m1] === Step 2/2: 运行 M1 真机闭环 Demo + 跨进程确定性重放核对 ==="
runuser -u ubuntu -- env \
  HOME=/home/ubuntu \
  USER=ubuntu \
  LOGNAME=ubuntu \
  DISPLAY=:99 \
  XDG_RUNTIME_DIR=/run/user/1000 \
  LIBGL_ALWAYS_SOFTWARE=1 \
  ABP_HOME="$LOCAL_ABP_HOME" \
  PYTHONPATH="$REPO_ROOT/src" \
  OPENBLAS_NUM_THREADS=1 \
  OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 \
  NO_PROXY=127.0.0.1,localhost \
  "$PYTHON" "$REPO_ROOT/scripts/run_m1_demo.py" \
  --out-dir "$REPO_ROOT/runs/m1_demo" "$@"

echo "[run_m1] M1 验收全部通过！"
