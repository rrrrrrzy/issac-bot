#!/usr/bin/env bash
# M3 统一执行入口：全房间 16x28 + 分怪/Boss前摇感知 + clear/goto_cell/hold 目标条件化 RL
# 用法：
#   bash scripts/run_m3.sh test                    # 运行全部离线单元测试 (pytest)
#   bash scripts/run_m3.sh catalog [args...]       # 构建真实游戏房型目录 (普通1x1/大房 + Boss + Miniboss)
#   bash scripts/run_m3.sh smoke [args...]         # 短跑 M3 PPO 冒烟测试 (4 workers, 2048 steps)
#   bash scripts/run_m3.sh train [args...]         # 正式 M3 GPU PPO 训练
#   bash scripts/run_m3.sh eval [args...]          # 未见真实房型(含Boss/Miniboss/大房)评测 + 敌人敏感度 + M1回放
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ISSAC_BASE=$(cd "$REPO_ROOT/.." && pwd)
PYTHON="$REPO_ROOT/.venv/bin/python"
SHARED_ABP_HOME="${SHARED_ABP_HOME:-$ISSAC_BASE/isaac-abplus}"
LOCAL_ABP_HOME="${LOCAL_ABP_HOME:-/tmp/isaac-abplus}"

cmd="${1:-test}"
shift || true

run_as_ubuntu() {
  if ! pgrep -u ubuntu -x steam >/dev/null 2>&1; then
    echo "[run_m3] 未检测到运行中的桌面版 Steam 客户端 (ubuntu 用户)。请先运行 bash scripts/steam_desktop.sh start" >&2
    exit 3
  fi
  mkdir -p "$LOCAL_ABP_HOME/instances" "$REPO_ROOT/runs" /run/user/1000
  ln -sfn "$SHARED_ABP_HOME/runtime" "$LOCAL_ABP_HOME/runtime"
  ln -sfn "$SHARED_ABP_HOME/tools" "$LOCAL_ABP_HOME/tools"
  chown -R ubuntu:ubuntu "$LOCAL_ABP_HOME" "$REPO_ROOT/runs" /run/user/1000

  cd "$REPO_ROOT"
  runuser -u ubuntu -- env \
    HOME=/home/ubuntu \
    USER=ubuntu \
    LOGNAME=ubuntu \
    DISPLAY=:99 \
    XDG_RUNTIME_DIR=/run/user/1000 \
    LIBGL_ALWAYS_SOFTWARE=1 \
    ABP_HOME="$LOCAL_ABP_HOME" \
    PYTHONPATH="$REPO_ROOT/src" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NO_PROXY=127.0.0.1,localhost \
    "$@"
}

case "$cmd" in
  test)
    PYTHONPATH="$REPO_ROOT/src" "$PYTHON" -m pytest -v "$REPO_ROOT/tests" "$@"
    ;;
  catalog)
    run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/build_m3_catalog.py" \
      --out "$REPO_ROOT/runs/m3_catalog/rooms_catalog.json" "$@"
    ;;
  train)
    run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/train_m3.py" \
      --catalog "$REPO_ROOT/runs/m3_catalog/rooms_catalog.json" \
      --run-dir "$REPO_ROOT/runs/m3_ppo" "$@"
    ;;
  eval)
    run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/eval_m3.py" \
      --catalog "$REPO_ROOT/runs/m3_catalog/rooms_catalog.json" "$@"
    ;;
  smoke)
    echo "[run_m3] === 1/3 离线单元测试 ==="
    PYTHONPATH="$REPO_ROOT/src" "$PYTHON" -m pytest -v "$REPO_ROOT/tests"
    if [ ! -f "$REPO_ROOT/runs/m3_catalog/rooms_catalog.json" ]; then
      echo "[run_m3] === 2/3 构建真实游戏房型目录 (普通1x1/大房 + Boss + Miniboss) ==="
      run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/build_m3_catalog.py" \
        --out "$REPO_ROOT/runs/m3_catalog/rooms_catalog.json"
    fi
    echo "[run_m3] === 3/3 M3 全房间 + Boss/Miniboss GPU PPO 冒烟 (4 workers, 2048 steps) ==="
    run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/train_m3.py" \
      --catalog "$REPO_ROOT/runs/m3_catalog/rooms_catalog.json" \
      --run-dir "$REPO_ROOT/runs/m3_smoke" \
      --num-envs 4 --rollout-steps 64 --chunk-len 16 --total-steps 2048 \
      --minibatch-chunks 8 --log-interval 1 --save-interval 8 "$@"
    ;;
  *)
    echo "用法: $0 {test|catalog|smoke|train|eval} [args...]" >&2
    exit 2
    ;;
esac
