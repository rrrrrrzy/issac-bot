#!/usr/bin/env bash
# M2 统一执行入口：以 ubuntu 用户在无头离线 Steam + DISPLAY=:99 + 本地高速 ABP_HOME 下运行
# 用法：
#   bash scripts/run_m2.sh test                    # 运行全部离线单元测试 (pytest)
#   bash scripts/run_m2.sh anchors [args...]       # 构建训练/评测战斗房锚点池
#   bash scripts/run_m2.sh smoke                   # 短跑 PPO 冒烟测试 (验证采样+GPU反传+评测+M1接入)
#   bash scripts/run_m2.sh train [args...]         # 正式 GPU PPO 训练
#   bash scripts/run_m2.sh eval [args...]          # 固定 holdout 评测 + M1 仲裁层闭环验证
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
    echo "[run_m2] 未检测到运行中的桌面版 Steam 客户端 (ubuntu 用户)。请先运行 bash scripts/steam_desktop.sh start" >&2
    exit 3
  fi
  mkdir -p "$LOCAL_ABP_HOME/instances" "$REPO_ROOT/runs" /run/user/1000
  ln -sfn "$SHARED_ABP_HOME/runtime" "$LOCAL_ABP_HOME/runtime"
  ln -sfn "$SHARED_ABP_HOME/tools" "$LOCAL_ABP_HOME/tools"
  chown -R ubuntu:ubuntu "$LOCAL_ABP_HOME" "$REPO_ROOT/runs" /run/user/1000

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
  anchors)
    run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/build_m2_anchors.py" \
      --out-dir "$REPO_ROOT/runs/m2_anchors" "$@"
    ;;
  train)
    run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/train_m2.py" \
      --anchors "$REPO_ROOT/runs/m2_anchors/train_anchors.json" \
      --run-dir "$REPO_ROOT/runs/m2_ppo" "$@"
    ;;
  eval)
    run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/eval_m2.py" \
      --anchors "$REPO_ROOT/runs/m2_anchors/eval_anchors.json" "$@"
    ;;
  smoke)
    echo "[run_m2] === 1/3 离线单元测试 ==="
    PYTHONPATH="$REPO_ROOT/src" "$PYTHON" -m pytest -v "$REPO_ROOT/tests"
    if [ ! -f "$REPO_ROOT/runs/m2_anchors/train_anchors.json" ]; then
      echo "[run_m2] === 2/3 构建最小冒烟锚点池 ==="
      run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/build_m2_anchors.py" \
        --out-dir "$REPO_ROOT/runs/m2_anchors" \
        --train-seeds 8 --eval-seeds 4 --workers 4
    fi
    echo "[run_m2] === 3/3 GPU PPO 短跑冒烟 (4 workers, 4096 steps) ==="
    run_as_ubuntu "$PYTHON" "$REPO_ROOT/scripts/train_m2.py" \
      --anchors "$REPO_ROOT/runs/m2_anchors/train_anchors.json" \
      --run-dir "$REPO_ROOT/runs/m2_smoke" \
      --num-envs 4 --rollout-steps 64 --chunk-len 16 --total-steps 4096 \
      --minibatch-chunks 8 --log-interval 1 --save-interval 16 "$@"
    ;;
  *)
    echo "用法: $0 {test|anchors|smoke|train|eval} [args...]" >&2
    exit 2
    ;;
esac
