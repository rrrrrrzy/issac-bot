"""Strictly read-only Steam Cloud & macOS Afterbirth+ pre-flight safety checks.

IMPORTANT GUARANTEE:
This module NEVER opens any Steam or Isaac save/config file for writing, NEVER
modifies `options.ini`, NEVER touches `persistentgamedata*.dat`, and NEVER
writes to Steam's `userdata/` or `config/` directories.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

DEFAULT_ISAAC_DATA_DIR = Path.home() / "Library" / "Application Support" / "Binding of Isaac Afterbirth+"
DEFAULT_ISAAC_MODS_DIR = Path.home() / "Library" / "Application Support" / "Binding of Isaac Afterbirth+ Mods"
DEFAULT_STEAM_DIR = Path.home() / "Library" / "Application Support" / "Steam"
MOD_DIR_NAME = "issac_bot_local"


@dataclass(frozen=True)
class SafetyReport:
    """Result of strictly read-only Steam Cloud & mod environment inspection."""

    options_ini_path: Path
    options_ini_exists: bool
    steam_cloud_enabled: bool | None  # None if unknown / file missing
    enable_mods: bool | None
    pause_on_focus_lost: bool | None
    steam_loginusers_path: Path
    steam_offline_mode: bool | None  # True if WantsOfflineMode="1" for active user
    mod_path: Path
    mod_installed: bool
    warnings: tuple[str, ...]
    blockers: tuple[str, ...]

    @property
    def cloud_safe(self) -> bool:
        """True when Steam Cloud sync is confirmed disabled or Steam is in Offline Mode."""
        if self.steam_offline_mode is True:
            return True
        if self.steam_cloud_enabled is False:
            return True
        return False

    @property
    def ready_to_play(self) -> bool:
        return len(self.blockers) == 0


def _parse_ini_int(text: str, key: str) -> int | None:
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=\s*(-?\d+)\s*$", re.MULTILINE | re.IGNORECASE)
    m = pattern.search(text)
    return int(m.group(1)) if m else None


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _read_steam_offline_mode(loginusers_path: Path) -> bool | None:
    """Read-only check of Steam `loginusers.vdf` for WantsOfflineMode on MostRecent user."""
    if not _safe_is_file(loginusers_path):
        return None
    try:
        text = loginusers_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    # Split into user blocks keyed by 64-bit SteamID ("7656...")
    blocks = re.findall(r'"\d{15,20}"\s*\{([^}]*)\}', text, flags=re.DOTALL)
    if not blocks:
        return None

    most_recent_blocks = [b for b in blocks if re.search(r'"MostRecent"\s+"1"', b, flags=re.IGNORECASE)]
    targets = most_recent_blocks if most_recent_blocks else blocks
    for blk in targets:
        m = re.search(r'"WantsOfflineMode"\s+"(\d+)"', blk, flags=re.IGNORECASE)
        if m:
            return m.group(1) == "1"
    return False


def check_local_safety(
    *,
    isaac_data_dir: Path | None = None,
    isaac_mods_dir: Path | None = None,
    steam_dir: Path | None = None,
    require_mod: bool = True,
) -> SafetyReport:
    """Perform strictly read-only pre-flight checks before connecting to local Isaac."""
    data_dir = Path(isaac_data_dir) if isaac_data_dir is not None else DEFAULT_ISAAC_DATA_DIR
    mods_dir = Path(isaac_mods_dir) if isaac_mods_dir is not None else DEFAULT_ISAAC_MODS_DIR
    s_dir = Path(steam_dir) if steam_dir is not None else DEFAULT_STEAM_DIR

    options_path = data_dir / "options.ini"
    loginusers_path = s_dir / "config" / "loginusers.vdf"
    mod_path = mods_dir / MOD_DIR_NAME

    options_exists = _safe_is_file(options_path)
    steam_cloud: bool | None = None
    enable_mods: bool | None = None
    pause_on_focus_lost: bool | None = None

    if options_exists:
        try:
            ini_text = options_path.read_text(encoding="utf-8", errors="ignore")
            sc = _parse_ini_int(ini_text, "SteamCloud")
            em = _parse_ini_int(ini_text, "EnableMods")
            pf = _parse_ini_int(ini_text, "PauseOnFocusLost")
            steam_cloud = None if sc is None else (sc != 0)
            enable_mods = None if em is None else (em != 0)
            pause_on_focus_lost = None if pf is None else (pf != 0)
        except OSError:
            pass

    steam_offline = _read_steam_offline_mode(loginusers_path)
    mod_installed = _safe_is_file(mod_path / "main.lua")

    warnings: list[str] = []
    blockers: list[str] = []

    # Steam Cloud protection guard (never modifies files; only warns/blocks if unsafe)
    if steam_cloud is True and steam_offline is not True:
        blockers.append(
            "检测到本地 options.ini 中 SteamCloud=1 且 Steam 未处于离线模式！"
            "为防止触碰/污染你的 Steam 云存档，默认阻止启动。"
        )
    elif steam_cloud is None and steam_offline is not True:
        warnings.append(
            "未能确认 SteamCloud 是否关闭（未找到 options.ini 或字段缺失），且 Steam 未处于离线模式。"
            "请确认已在 Steam 中切换离线模式或对本作关闭云存档。"
        )

    if enable_mods is False:
        warnings.append(
            "options.ini 中 EnableMods=0，游戏可能不会加载本地桥接 Mod。"
            "请在游戏主菜单 Mods 界面手动开启 `issac_bot_local`。"
        )

    if pause_on_focus_lost is True:
        warnings.append(
            "options.ini 中 PauseOnFocusLost=1：切出游戏窗口到终端时游戏会自动暂停（不影响只看游戏窗口游玩）。"
        )

    if require_mod and not mod_installed:
        warnings.append(
            f"尚未在 Mods 目录检测到 {MOD_DIR_NAME}（{mod_path}）。"
            "请先运行 `bash scripts/install_local_mod.sh` 安装桥接 Mod。"
        )

    return SafetyReport(
        options_ini_path=options_path,
        options_ini_exists=options_exists,
        steam_cloud_enabled=steam_cloud,
        enable_mods=enable_mods,
        pause_on_focus_lost=pause_on_focus_lost,
        steam_loginusers_path=loginusers_path,
        steam_offline_mode=steam_offline,
        mod_path=mod_path,
        mod_installed=mod_installed,
        warnings=tuple(warnings),
        blockers=tuple(blockers),
    )


def _yn(val: bool | None, yes: str = "是", no: str = "否", unk: str = "未知") -> str:
    if val is True:
        return yes
    if val is False:
        return no
    return unk


def format_safety_report(report: SafetyReport) -> str:
    """Format a human-readable Chinese pre-flight safety check summary."""
    lines = [
        "=== 本地游玩只读安全自检（绝不修改任何 Steam / 存档文件） ===",
        f"  options.ini          : {report.options_ini_path} ({'存在' if report.options_ini_exists else '未找到'})",
        f"  SteamCloud (只读)    : {_yn(report.steam_cloud_enabled, '1 (已开启)', '0 (已关闭)')}",
        f"  Steam 离线模式 (只读): {_yn(report.steam_offline_mode, '是 (WantsOfflineMode=1)', '否 (在线)')}",
        f"  EnableMods (只读)    : {_yn(report.enable_mods, '1 (已开启)', '0 (未开启)')}",
        f"  本地桥接 Mod         : {'已安装' if report.mod_installed else '未安装'} ({report.mod_path})",
    ]
    if report.warnings:
        lines.append("  [提示]")
        for w in report.warnings:
            lines.append(f"    - {w}")
    if report.blockers:
        lines.append("  [安全拦截]")
        for b in report.blockers:
            lines.append(f"    ! {b}")
        lines.extend(
            [
                "  [安全操作建议（任选其一，本程序绝不会自动修改你的 Steam 配置）]",
                "    1) 推荐：在 Steam 客户端顶部菜单点击 Steam -> 进入离线模式，并在游戏内选择空存档槽（如 Save 3）。",
                "    2) 或在 Steam 库右键《以撒的结合》-> 属性 -> 通用 -> 关闭「在 Steam 云中保留游戏存档」。",
                "    3) 若你已在 Steam 属性里单独关闭本作云同步（options.ini 仍显示旧值），确认无误后可追加 --allow-online-steam 启动。",
            ]
        )
    else:
        lines.append("  [结论] 云存档保护检查通过。")
    return "\n".join(lines)
