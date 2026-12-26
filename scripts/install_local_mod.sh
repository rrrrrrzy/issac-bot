#!/usr/bin/env bash
# 将本地桥接 Mod (mods/issac_bot_local) 安装到 macOS Afterbirth+ Mods 目录。
#
# 安全保证：
#   - 仅操作「Binding of Isaac Afterbirth+ Mods/issac_bot_local」目录；
#   - 绝不读取、修改或写入任何 Steam 云存档目录、userdata、options.ini 或 persistentgamedata*.dat！
#
# 用法：
#   bash scripts/install_local_mod.sh              # 复制安装 Mod
#   bash scripts/install_local_mod.sh --symlink    # 以软链安装（改仓库代码即生效）
#   bash scripts/install_local_mod.sh --uninstall  # 卸载 Mod
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC_MOD="$REPO_ROOT/mods/issac_bot_local"
MODS_ROOT="${ISAAC_MODS_DIR:-$HOME/Library/Application Support/Binding of Isaac Afterbirth+ Mods}"
MODE="copy"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --symlink)
      MODE="symlink"
      shift
      ;;
    --uninstall)
      MODE="uninstall"
      shift
      ;;
    --mods-dir)
      MODS_ROOT="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "[install_local_mod] 未知参数: $1" >&2
      exit 2
      ;;
  esac
done

DST_MOD="$MODS_ROOT/issac_bot_local"

echo "[install_local_mod] 目标 Mods 目录: $DST_MOD"
echo "[install_local_mod] 安全说明: 本脚本绝不修改 options.ini、游戏存档或任何 Steam 云文档目录。"

if [ "$MODE" = "uninstall" ]; then
  if [ -L "$DST_MOD" ] || [ -d "$DST_MOD" ]; then
    rm -rf "$DST_MOD"
    echo "[install_local_mod] 已卸载 Mod: $DST_MOD"
  else
    echo "[install_local_mod] 未发现已安装的 Mod，无需卸载。"
  fi
  exit 0
fi

if [ ! -f "$SRC_MOD/main.lua" ]; then
  echo "[install_local_mod] 错误：未找到源码 $SRC_MOD/main.lua" >&2
  exit 1
fi

mkdir -p "$MODS_ROOT"
rm -rf "$DST_MOD"

if [ "$MODE" = "symlink" ]; then
  ln -s "$SRC_MOD" "$DST_MOD"
  echo "[install_local_mod] 已软链安装 Mod: $DST_MOD -> $SRC_MOD"
else
  cp -R "$SRC_MOD" "$DST_MOD"
  echo "[install_local_mod] 已复制安装 Mod -> $DST_MOD"
fi

echo ""
echo "[install_local_mod] 下一步："
echo "  1) 保护云存档：将 Steam 切到「离线模式」，或在 Steam 库右键游戏 -> 属性 -> 通用 -> 关闭云存档（并选空存档槽）。"
echo "  2) 在 Steam 游戏属性 -> 启动选项中填入: --luadebug"
echo "  3) 运行只读安全自检: python3 scripts/play_local.py --check-safety"
echo "  4) 启动本地推理桥:   python3 scripts/play_local.py --ckpt runs/m3_ppo_v3/best.pt"
