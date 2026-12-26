"""Lock-free, deadlock-proof atomic file IPC between Isaac Lua Mod and Python.

All transient IPC files live strictly under `/tmp/issac_bot_bridge` (or a user-
chosen `--ipc-dir`) and never touch any Steam or Isaac save/config directories.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Mapping

DEFAULT_IPC_DIR = Path("/tmp/issac_bot_bridge")


class FileBridge:
    """Atomic JSON file exchange between `mods/issac_bot_local/main.lua` and Python."""

    def __init__(self, ipc_dir: str | Path = DEFAULT_IPC_DIR) -> None:
        self.ipc_dir = Path(ipc_dir)
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.ipc_dir / "state.json"
        self.action_path = self.ipc_dir / "action.json"
        self._action_tmp = self.ipc_dir / "action.json.tmp"
        self._last_seq: int = -1
        self._last_run_id: int | None = None

    def reset_cursor(self) -> None:
        self._last_seq = -1
        self._last_run_id = None

    def read_state(self) -> dict[str, Any] | None:
        """Return the latest state dict if a fresh `seq` arrived, else None."""
        try:
            text = self.state_path.read_text(encoding="utf-8")
        except OSError:
            return None
        if not text:
            return None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None

        seq = int(data.get("seq", -1))
        run_id = int(data.get("run_id", 0))
        if (
            self._last_run_id is not None
            and run_id == self._last_run_id
            and seq <= self._last_seq
            and not (seq <= 3 and self._last_seq > 10)
        ):
            return None
        self._last_seq = seq
        self._last_run_id = run_id
        return data

    def write_action(self, payload: Mapping[str, Any]) -> None:
        """Atomically publish the next action/HUD payload for Lua to consume."""
        out = dict(payload)
        out.setdefault("ts", time.time())
        encoded = json.dumps(out, separators=(",", ":"), ensure_ascii=False)
        self._action_tmp.write_text(encoded, encoding="utf-8")
        os.replace(self._action_tmp, self.action_path)

    def write_inactive(self, *, seq: int = 0, game_frame: int = 0, status: str = "DISCONNECTED") -> None:
        """Immediately release all controls back to the human player."""
        self.write_action(
            {
                "seq": int(seq),
                "game_frame": int(game_frame),
                "active": False,
                "control_utility": False,
                "mode": "manual",
                "style": "steady",
                "move": 0,
                "shoot": 0,
                "bomb": 0,
                "item": 0,
                "pill": 0,
                "drop": 0,
                "status": status,
            }
        )
