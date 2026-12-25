#!/usr/bin/env bash
# 确保容器重启后所需的系统运行库、桌面版 Steam + noVNC 栈、持久化 Python 虚拟环境 (.venv) 与 SteamCMD 均就绪。
# 原因：当前容器根分区 / 为临时 overlay，重启后会丢失 apt 包和 /root、/home/ubuntu 下的文件；
#       所有持久资产统一放在 /share/raoziyang/issac 下。
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ISSAC_BASE=$(cd "$REPO_ROOT/.." && pwd)
VENV_DIR="$REPO_ROOT/.venv"
TOOLS_DIR="$ISSAC_BASE/tools"
STEAMCMD_DIR="$TOOLS_DIR/steamcmd"
STEAM_HOME="$TOOLS_DIR/steam_home"
STEAM_DEB="$TOOLS_DIR/debs/steam.deb"

if ! dpkg --print-foreign-architectures | grep -qx "i386"; then
  echo "[ensure_env] 启用 i386 多架构支持..."
  dpkg --add-architecture i386
fi

APT_PKGS=(
  xvfb xauth libgl1-mesa-dri libgl1 libglu1-mesa libopenal1
  libx11-6 libxi6 libxrandr2 libxxf86vm1 libxtst6 libxinerama1 libxcursor1
  steam-libs-i386:i386 libgl1-mesa-dri:i386 libgl1:i386
  dbus-x11 libnss3 lsof file xz-utils xterm zenity python3-apt
  x11vnc novnc websockify openbox procps scrot
  ca-certificates curl gcc libc6-dev
)

missing_pkgs=()
for pkg in "${APT_PKGS[@]}"; do
  if ! dpkg -s "$pkg" >/dev/null 2>&1; then
    missing_pkgs+=("$pkg")
  fi
done

need_steam_deb=0
if ! dpkg -s steam-launcher >/dev/null 2>&1; then
  need_steam_deb=1
  mkdir -p "$TOOLS_DIR/debs"
  if [ ! -f "$STEAM_DEB" ]; then
    echo "[ensure_env] 下载官方桌面版 steam.deb -> $STEAM_DEB"
    curl -fsSL https://cdn.akamai.steamstatic.com/client/installer/steam.deb -o "$STEAM_DEB"
  fi
fi

if [ "${#missing_pkgs[@]}" -gt 0 ] || [ "$need_steam_deb" -eq 1 ]; then
  echo "[ensure_env] 安装缺失的系统运行库与 Steam 桌面依赖..."
  extra_debs=()
  if [ "$need_steam_deb" -eq 1 ]; then
    extra_debs+=("$STEAM_DEB")
  fi
  # 内网镜像 mirrors.baidubce.com 不能走本地 Clash 代理 (127.0.0.1:7890)
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::http::Proxy=false update -qq
  env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY \
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::http::Proxy=false install -y --no-install-recommends \
    "${missing_pkgs[@]}" "${extra_debs[@]}"
else
  echo "[ensure_env] 系统运行库与桌面版 Steam 依赖已齐全。"
fi

if [ ! -x "$VENV_DIR/bin/python" ]; then
  echo "[ensure_env] 创建持久化 Python 3.12 虚拟环境: $VENV_DIR"
  uv venv --system-site-packages --python /usr/bin/python3.12 "$VENV_DIR"
fi

if ! "$VENV_DIR/bin/python" -c "import isaac_bridge, pytest" >/dev/null 2>&1; then
  echo "[ensure_env] 安装 AIsaac SDK 0.2.0 (isaacrl-abp) 与 pytest..."
  UV_LINK_MODE=copy uv pip install --python "$VENV_DIR/bin/python" "$REPO_ROOT/vendor/AIsaac/sdk" pytest
else
  echo "[ensure_env] AIsaac SDK 0.2.0 与 pytest 已安装。"
fi

mkdir -p "$STEAMCMD_DIR" "$STEAM_HOME"
if [ ! -x "$STEAMCMD_DIR/steamcmd.sh" ]; then
  echo "[ensure_env] 下载并解压独立版 SteamCMD -> $STEAMCMD_DIR"
  TAR_PATH="$TOOLS_DIR/steamcmd_linux.tar.gz"
  if [ ! -f "$TAR_PATH" ]; then
    curl -fsSL https://steamcdn-a.akamaihd.net/client/installer/steamcmd_linux.tar.gz -o "$TAR_PATH"
  fi
  tar -xzf "$TAR_PATH" -C "$STEAMCMD_DIR"
else
  echo "[ensure_env] SteamCMD 已就绪: $STEAMCMD_DIR/steamcmd.sh"
fi

echo "[ensure_env] 运行 AIsaac 0.2.0 离线接口自检..."
"$VENV_DIR/bin/python" "$REPO_ROOT/vendor/AIsaac/sdk/examples/check_api.py"

echo "[ensure_env] 全部基础环境就绪！"
