#!/usr/bin/env bash
# M0 验收一键执行脚本：
# 1. 确保基础运行库、.venv 与桌面版 Steam(:99) 就绪，并跑离线接口自检 (check_api.py)
# 2. 准备本地高速运行目录 /tmp/isaac-abplus（符号链接只读 runtime/ 与 tools/，instances/ 落本地盘）
# 3. 以与 Steam 客户端一致的 ubuntu 用户在 DISPLAY=:99 下跑官方真机冒烟测试 (smoke.py)
# 4. 跑吞吐与延迟基准测试 (m0_benchmark.py -> runs/m0_benchmark.json)
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ISSAC_BASE=$(cd "$REPO_ROOT/.." && pwd)
PYTHON="$REPO_ROOT/.venv/bin/python"
SHARED_ABP_HOME="${SHARED_ABP_HOME:-$ISSAC_BASE/isaac-abplus}"
LOCAL_ABP_HOME="${LOCAL_ABP_HOME:-/tmp/isaac-abplus}"

bash "$REPO_ROOT/scripts/ensure_env.sh"

if [ ! -f "$SHARED_ABP_HOME/runtime/isaac.x64" ]; then
  if [ -f "$ISSAC_BASE/isaac-game/isaac.x64" ]; then
    echo "[run_m0] 检测到 $ISSAC_BASE/isaac-game/isaac.x64，正在构建 $SHARED_ABP_HOME..."
    bash "$REPO_ROOT/vendor/AIsaac/sdk/engine/setup_runtime.sh" \
      --game-dir "$ISSAC_BASE/isaac-game" \
      --home "$SHARED_ABP_HOME"
  else
    echo "[run_m0] 未找到游戏目录，请先运行: bash scripts/download_isaac.sh <你的Steam账号>" >&2
    exit 2
  fi
fi

# 检查 ubuntu 用户下的桌面版 Steam 是否在运行且已登录
if ! pgrep -u ubuntu -x steam >/dev/null 2>&1; then
  echo "[run_m0] 尚未检测到运行中的桌面版 Steam 客户端 (ubuntu 用户)。" >&2
  echo "[run_m0] 请先运行: bash scripts/steam_desktop.sh start 并在 http://localhost:6080/vnc.html?autoconnect=true 登录 Steam。" >&2
  exit 3
fi

# 构建本地高速 ABP_HOME（instances 在本地盘，避免网络盘 CFS 锁与小文件延迟）
mkdir -p "$LOCAL_ABP_HOME/instances" "$REPO_ROOT/runs" /run/user/1000
ln -sfn "$SHARED_ABP_HOME/runtime" "$LOCAL_ABP_HOME/runtime"
ln -sfn "$SHARED_ABP_HOME/tools" "$LOCAL_ABP_HOME/tools"
chown -R ubuntu:ubuntu "$LOCAL_ABP_HOME" "$REPO_ROOT/runs" /run/user/1000

RUN_AS_UBUNTU=(
  runuser -u ubuntu -- env
  HOME=/home/ubuntu
  USER=ubuntu
  LOGNAME=ubuntu
  DISPLAY=:99
  XDG_RUNTIME_DIR=/run/user/1000
  LIBGL_ALWAYS_SOFTWARE=1
  ABP_HOME="$LOCAL_ABP_HOME"
  OPENBLAS_NUM_THREADS=1
  OMP_NUM_THREADS=1
  MKL_NUM_THREADS=1
  NO_PROXY=127.0.0.1,localhost
)

echo "[run_m0] === Step 1/2: 运行 AIsaac 0.2.0 官方真机冒烟测试 (smoke.py) ==="
"${RUN_AS_UBUNTU[@]}" "$PYTHON" "$REPO_ROOT/vendor/AIsaac/sdk/examples/smoke.py"

echo "[run_m0] === Step 2/2: 运行 M0 吞吐与 fork/reset 延迟基准测试 ==="
"${RUN_AS_UBUNTU[@]}" "$PYTHON" "$REPO_ROOT/scripts/m0_benchmark.py" \
  --out "$REPO_ROOT/runs/m0_benchmark.json" "$@"

echo "[run_m0] M0 环境验证与基准测试全部通过！"
