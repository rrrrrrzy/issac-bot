#!/usr/bin/env bash
# 使用持久化 SteamCMD 交互式登录并下载《以撒的结合：胎衣+》(Afterbirth+ Linux x86-64)，
# 校验 isaac.x64 SHA-256 后自动执行 setup_runtime.sh 构建 $ABP_HOME。
#
# 用法：
#   bash scripts/download_isaac.sh <你的Steam账号>
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ISSAC_BASE=$(cd "$REPO_ROOT/.." && pwd)

STEAMCMD="$ISSAC_BASE/tools/steamcmd/steamcmd.sh"
export HOME="$ISSAC_BASE/tools/steam_home"
GAME_DIR="${GAME_DIR:-$ISSAC_BASE/isaac-game}"
export ABP_HOME="${ABP_HOME:-$ISSAC_BASE/isaac-abplus}"
EXPECTED_SHA256="4cf33d83b79338bf4b302a3d8b554d88a96c017c0a7bec0deb625bbaac1f0f15"

bash "$REPO_ROOT/scripts/ensure_env.sh"

STEAM_USER="${1:-}"
if [ -z "$STEAM_USER" ]; then
  read -r -p "请输入拥有 Rebirth + Afterbirth + Afterbirth+ 的 Steam 账号名: " STEAM_USER
fi
if [ -z "$STEAM_USER" ]; then
  echo "错误：Steam 账号名不能为空。" >&2
  exit 1
fi

mkdir -p "$GAME_DIR" "$HOME"
echo "[download_isaac] 开始通过 SteamCMD 下载 App 250900 (Linux 版) -> $GAME_DIR"
echo "[download_isaac] 注意：登录凭证与 Steam Guard 会话保存在持久化目录 $HOME"

"$STEAMCMD" \
  +@sSteamCmdForcePlatformType linux \
  +force_install_dir "$GAME_DIR" \
  +login "$STEAM_USER" \
  +app_update 250900 validate \
  +quit

if [ ! -f "$GAME_DIR/isaac.x64" ]; then
  echo "错误：$GAME_DIR 下未找到 isaac.x64，请检查账号是否拥有本体及 Afterbirth+ DLC。" >&2
  ls -la "$GAME_DIR" >&2 || true
  exit 1
fi

ACTUAL_SHA256=$(sha256sum "$GAME_DIR/isaac.x64" | awk '{print $1}')
echo "[download_isaac] isaac.x64 sha256 = $ACTUAL_SHA256"
if [ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]; then
  echo "警告：当前下载的 isaac.x64 sha256 与 AIsaac 要求的 build 22878971 ($EXPECTED_SHA256) 不一致！" >&2
  echo "若账号仅安装了 Rebirth/Afterbirth 而缺少 Afterbirth+ (570660)，或构建版本不同，请参考 docs/env-setup.md 使用 DepotDownloader 拉取 build 22878971。" >&2
  exit 1
fi

echo "[download_isaac] SHA-256 校验通过！正在构建 AIsaac runtime -> $ABP_HOME"
bash "$REPO_ROOT/vendor/AIsaac/sdk/engine/setup_runtime.sh" \
  --game-dir "$GAME_DIR" \
  --home "$ABP_HOME"

echo "[download_isaac] 完成！现在可以运行 M0 冒烟与吞吐测试："
echo "  bash scripts/run_m0.sh"
