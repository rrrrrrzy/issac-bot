"""Local macOS Afterbirth+ play package (Lua Mod + zero-intrusion Steam Cloud safety + Python RL bridge)."""
from typing import Any

from .ipc import DEFAULT_IPC_DIR, FileBridge
from .safety import SafetyReport, check_local_safety, format_safety_report

__all__ = [
    "ControlMode",
    "DEFAULT_IPC_DIR",
    "FileBridge",
    "LocalPlayController",
    "SafetyReport",
    "SessionStats",
    "build_v3_frame",
    "check_local_safety",
    "format_safety_report",
    "hash_anim_id",
]


def __getattr__(name: str) -> Any:
    if name in ("ControlMode", "LocalPlayController", "SessionStats"):
        from . import controller

        return getattr(controller, name)
    if name in ("build_v3_frame", "hash_anim_id"):
        from . import v3_builder

        return getattr(v3_builder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
