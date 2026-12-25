#!/usr/bin/env bash
# 管理无头桌面版 Steam 客户端 + Xvfb(:99) + Openbox + x11vnc + noVNC(127.0.0.1:6080)。
#
# 背景：Steam 版 Linux isaac.x64 在每次进程启动时都会调用 SteamAPI_Init() 检查同一用户下
#       是否运行着已登录的桌面版 Steam 客户端（ubuntu12_32/steam）。
#       由于官方桌面版 Steam 禁止以 root(uid=0) 运行，本脚本统一使用系统普通用户 ubuntu(uid=1000)
#       运行 Steam 与游戏实例，并提供会话持久化备份到 /share/raoziyang/issac/tools/。
#
# 用法：
#   bash scripts/steam_desktop.sh start    # 启动 Xvfb + noVNC(127.0.0.1:6080) + Steam
#   bash scripts/steam_desktop.sh status   # 查看进程与 Steam 登录状态
#   bash scripts/steam_desktop.sh save     # 将已登录的 Steam 客户端与会话备份到持久化 /share
#   bash scripts/steam_desktop.sh stop     # 停止全部相关进程
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ISSAC_BASE=$(cd "$REPO_ROOT/.." && pwd)
BACKUP_TAR="$ISSAC_BASE/tools/ubuntu_steam_backup.tar.gz"
OFFLINE_OVERLAY_TAR="$ISSAC_BASE/tools/ubuntu_steam_offline_config.tar.gz"
LOG_DIR="/tmp/steam-desktop"
DISPLAY_NUM=":99"
VNC_PORT=5999
NOVNC_PORT=6080

mkdir -p "$LOG_DIR" /home/ubuntu /run/user/1000
chown ubuntu:ubuntu /home/ubuntu /run/user/1000
chmod 700 /run/user/1000

cmd="${1:-status}"

restore_if_needed() {
  if [ ! -d "/home/ubuntu/.local/share/Steam/ubuntu12_32" ] && [ -f "$BACKUP_TAR" ]; then
    echo "[steam_desktop] 检测到持久化备份 $BACKUP_TAR，正在恢复 Steam 客户端与登录会话..."
    tar -xzf "$BACKUP_TAR" -C /home/ubuntu
    if [ -f "$OFFLINE_OVERLAY_TAR" ]; then
      echo "[steam_desktop] 应用离线模式与 DRM 凭证配置覆盖层 $OFFLINE_OVERLAY_TAR..."
      tar -xzf "$OFFLINE_OVERLAY_TAR" -C /home/ubuntu
    fi
    chown -R ubuntu:ubuntu /home/ubuntu
    echo "[steam_desktop] 恢复完成。"
  fi
}

start_stack() {
  restore_if_needed

  if ! pgrep -f "Xvfb ${DISPLAY_NUM}" >/dev/null 2>&1; then
    echo "[steam_desktop] 启动 Xvfb ${DISPLAY_NUM} (1280x800x24)..."
    nohup Xvfb "${DISPLAY_NUM}" -screen 0 1280x800x24 -ac +extension GLX +render -noreset -nolisten tcp \
      >"$LOG_DIR/xvfb.log" 2>&1 &
    sleep 1
  fi

  if ! pgrep -u ubuntu -x openbox >/dev/null 2>&1; then
    echo "[steam_desktop] 启动 Openbox 窗口管理器..."
    nohup runuser -u ubuntu -- env DISPLAY="${DISPLAY_NUM}" HOME=/home/ubuntu XDG_RUNTIME_DIR=/run/user/1000 \
      openbox >"$LOG_DIR/openbox.log" 2>&1 &
    sleep 1
  fi

  if ! pgrep -f "x11vnc.*-rfbport ${VNC_PORT}" >/dev/null 2>&1; then
    echo "[steam_desktop] 启动 x11vnc (127.0.0.1:${VNC_PORT})..."
    nohup x11vnc -display "${DISPLAY_NUM}" -rfbport "${VNC_PORT}" -localhost -forever -shared -nopw \
      >"$LOG_DIR/x11vnc.log" 2>&1 &
    sleep 1
  fi

  if ! pgrep -f "websockify.*${NOVNC_PORT}" >/dev/null 2>&1; then
    echo "[steam_desktop] 启动 noVNC 网页桌面 (http://127.0.0.1:${NOVNC_PORT}/vnc.html?autoconnect=true)..."
    nohup websockify --web=/usr/share/novnc/ "127.0.0.1:${NOVNC_PORT}" "127.0.0.1:${VNC_PORT}" \
      >"$LOG_DIR/novnc.log" 2>&1 &
    sleep 1
  fi

  if ! pgrep -u ubuntu -x steam >/dev/null 2>&1; then
    echo "[steam_desktop] 以 ubuntu 用户启动官方桌面版 Steam..."
    # 直接调用 /usr/lib/steam/bin_steam.sh 跳过容器内对宿主机 nvidia-gl:i386 的 apt 弹窗检查
    nohup runuser -u ubuntu -- env \
      HOME=/home/ubuntu \
      USER=ubuntu \
      LOGNAME=ubuntu \
      DISPLAY="${DISPLAY_NUM}" \
      XDG_RUNTIME_DIR=/run/user/1000 \
      LIBGL_ALWAYS_SOFTWARE=1 \
      HTTP_PROXY=http://127.0.0.1:7890 \
      HTTPS_PROXY=http://127.0.0.1:7890 \
      NO_PROXY=127.0.0.1,localhost \
      dbus-run-session -- /usr/lib/steam/bin_steam.sh -no-cef-sandbox -cef-disable-gpu \
      >"$LOG_DIR/steam.log" 2>&1 &
    sleep 2
  else
    echo "[steam_desktop] Steam 客户端已在运行。"
  fi

  show_status
}

show_status() {
  echo "=== [steam_desktop] 进程状态 ==="
  pgrep -af "Xvfb ${DISPLAY_NUM}|openbox|x11vnc|websockify|ubuntu12_32/steam|bin_steam.sh" || true
  echo ""
  echo "=== [steam_desktop] noVNC 访问地址 ==="
  echo "请在本地浏览器打开（VS Code Remote-SSH 会自动转发 6080 端口，或使用 ssh -L 6080:127.0.0.1:6080）："
  echo "  http://localhost:${NOVNC_PORT}/vnc.html?autoconnect=true"
  echo ""
  if [ -f /home/ubuntu/.local/share/Steam/logs/connection_log.txt ]; then
    echo "=== [steam_desktop] Steam 连接/登录日志 (最近 10 行) ==="
    tail -n 10 /home/ubuntu/.local/share/Steam/logs/connection_log.txt || true
  elif [ -f "$LOG_DIR/steam.log" ]; then
    echo "=== [steam_desktop] Steam 启动/更新日志 (最近 15 行) ==="
    tail -n 15 "$LOG_DIR/steam.log" || true
  fi
}

save_session() {
  if [ ! -d "/home/ubuntu/.local/share/Steam" ]; then
    echo "错误：尚未找到 /home/ubuntu/.local/share/Steam" >&2
    exit 1
  fi
  echo "[steam_desktop] 正在将 Steam 客户端与登录会话备份到持久化目录: $BACKUP_TAR ..."
  tar --exclude='Steam/steamapps/downloading' \
      --exclude='Steam/config/htmlcache' \
      --exclude='Steam/logs' \
      -czf "$BACKUP_TAR.tmp" -C /home/ubuntu .steam .local .config 2>/dev/null || \
  tar --exclude='Steam/steamapps/downloading' \
      --exclude='Steam/config/htmlcache' \
      --exclude='Steam/logs' \
      -czf "$BACKUP_TAR.tmp" -C /home/ubuntu .steam .local
  mv -f "$BACKUP_TAR.tmp" "$BACKUP_TAR"
  ls -lh "$BACKUP_TAR"
  echo "[steam_desktop] 备份完成！容器重启后 start 会自动恢复。"
}

stop_stack() {
  pkill -u ubuntu -f "steam" 2>/dev/null || true
  pkill -f "websockify.*${NOVNC_PORT}" 2>/dev/null || true
  pkill -f "x11vnc.*-rfbport ${VNC_PORT}" 2>/dev/null || true
  pkill -u ubuntu -x openbox 2>/dev/null || true
  pkill -f "Xvfb ${DISPLAY_NUM}" 2>/dev/null || true
  echo "[steam_desktop] 已停止。"
}

case "$cmd" in
  start) start_stack ;;
  foreground)
    start_stack
    echo "[steam_desktop] 守护模式运行中（保持 Xvfb + noVNC + Steam 存活）..."
    while pgrep -f "Xvfb ${DISPLAY_NUM}" >/dev/null 2>&1; do
      sleep 5
    done
    ;;
  status) show_status ;;
  save) save_session ;;
  stop) stop_stack ;;
  *)
    echo "用法: $0 {start|foreground|status|save|stop}" >&2
    exit 2
    ;;
esac
