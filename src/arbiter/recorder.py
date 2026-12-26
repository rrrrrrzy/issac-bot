"""Deterministic event logging, ABPS bundle persistence, and replay verification."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .obs import RoomSnapshot
from .protocol import ArbiterEvent
from .state_machine import ArbiterDecision


@dataclass(frozen=True)
class StepRecord:
    """One decision-step trace entry written to events.jsonl."""

    step: int
    frame: int
    mode: str
    action_code: int
    heads: tuple[int, int, int, int, int, int]
    room_id: tuple[int, ...]
    room_clear: bool
    enemies: int
    goal: dict[str, Any] | None
    mask: dict[str, bool]
    escalate_reason: str | None
    events: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "frame": self.frame,
            "mode": self.mode,
            "action_code": self.action_code,
            "heads": list(self.heads),
            "room_id": list(self.room_id),
            "room_clear": self.room_clear,
            "enemies": self.enemies,
            "goal": self.goal,
            "mask": self.mask,
            "escalate_reason": self.escalate_reason,
            "events": list(self.events),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "StepRecord":
        heads = tuple(int(x) for x in raw["heads"])
        if len(heads) != 6:
            raise ValueError(f"expected 6 action heads, got {heads!r}")
        return cls(
            step=int(raw["step"]),
            frame=int(raw["frame"]),
            mode=str(raw["mode"]),
            action_code=int(raw["action_code"]),
            heads=heads,  # type: ignore[arg-type]
            room_id=tuple(int(x) for x in raw.get("room_id", ())),
            room_clear=bool(raw["room_clear"]),
            enemies=int(raw["enemies"]),
            goal=dict(raw["goal"]) if raw.get("goal") is not None else None,
            mask={k: bool(v) for k, v in raw["mask"].items()},
            escalate_reason=raw.get("escalate_reason"),
            events=tuple(dict(e) for e in raw.get("events", ())),
        )


class EventLog:
    """In-memory and JSONL trace of Arbiter decisions and intervention events."""

    def __init__(self, records: Iterable[StepRecord] = ()) -> None:
        self.records: list[StepRecord] = list(records)

    def append(self, decision: ArbiterDecision, snapshot: RoomSnapshot) -> StepRecord:
        rec = StepRecord(
            step=decision.step,
            frame=decision.frame,
            mode=decision.mode.value,
            action_code=decision.action_code,
            heads=decision.heads,
            room_id=snapshot.room_id,
            room_clear=snapshot.room_clear,
            enemies=len(snapshot.active_enemies),
            goal=decision.active_goal.to_dict() if decision.active_goal is not None else None,
            mask=decision.mask.to_dict(),
            escalate_reason=decision.escalate_reason,
            events=tuple(e.to_dict() for e in decision.events),
        )
        self.records.append(rec)
        return rec

    def action_sequence(self) -> list[int]:
        return [r.action_code for r in self.records]

    def all_events(self) -> list[ArbiterEvent]:
        out: list[ArbiterEvent] = []
        for rec in self.records:
            for ev in rec.events:
                out.append(ArbiterEvent.from_dict(ev))
        return out

    def mode_transitions(self) -> list[tuple[int, str, str]]:
        out: list[tuple[int, str, str]] = []
        for ev in self.all_events():
            if ev.kind == "mode_changed":
                out.append((ev.step, str(ev.data["from_mode"]), str(ev.data["to_mode"])))
        return out

    def save_jsonl(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(r.to_dict(), separators=(",", ":"), ensure_ascii=False) for r in self.records]
        p.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return p

    @classmethod
    def load_jsonl(cls, path: str | Path) -> "EventLog":
        p = Path(path)
        records: list[StepRecord] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            records.append(StepRecord.from_dict(json.loads(line)))
        return cls(records)


def save_episode_bundle(
    bundle_dir: str | Path,
    *,
    env: Any,
    log: EventLog,
    game_seed: int,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Persist ABPS tape + Arbiter JSONL event log + metadata into one replay bundle."""
    from isaac_bridge.disk_state import Tape  # type: ignore[import-not-found]
    out_dir = Path(bundle_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tape_path = out_dir / "episode.abps"
    events_path = out_dir / "events.jsonl"
    meta_path = out_dir / "meta.json"

    tape_bytes = env.unwrapped.save_state(tape_path)
    tape = Tape.decode(tape_bytes)
    log.save_jsonl(events_path)

    meta: dict[str, Any] = {
        "game_seed": int(game_seed),
        "steps": len(log.records),
        "tape_words": len(tape.words),
        "tape_frames": int(tape.frames),
        "tape_bytes": len(tape_bytes),
        "tape_check": tape.check,
    }
    if metadata:
        meta.update(dict(metadata))
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"tape": tape_path, "events": events_path, "meta": meta_path}


def verify_episode_bundle(
    bundle_dir: str | Path,
    *,
    instance: Any,
    task: str = "floor",
) -> dict[str, Any]:
    """Deterministically replay a saved bundle on a fresh engine and assert exact match.

    Verifies BOTH:
    1. ABPS v1 tape restores with matching engine witness (DiskState.load_state).
    2. Re-stepping the recorded Arbiter EventLog action sequence from game_seed
       reaches a byte-identical visible-v3 observation and frame count.
    """
    import gymnasium as gym
    from isaac_bridge.disk_state import Tape  # type: ignore[import-not-found]
    from isaac_bridge.isaac_gym import ENV_ID  # type: ignore[import-not-found]
    bdir = Path(bundle_dir)
    tape_path = bdir / "episode.abps"
    events_path = bdir / "events.jsonl"
    meta = json.loads((bdir / "meta.json").read_text(encoding="utf-8"))
    log = EventLog.load_jsonl(events_path)
    actions = log.action_sequence()
    tape = Tape.decode(tape_path.read_bytes())

    tape_actions = [code for code, _rep in tape.commands()]
    if tape_actions != actions:
        raise AssertionError(
            f"action sequence mismatch between ABPS tape ({len(tape_actions)}) and events.jsonl ({len(actions)})"
        )

    horizon = max(len(actions) + 16, 64)
    # 1) Restore directly from ABPS tape (checks ABPGX witness hash internally)
    with gym.make(ENV_ID, instance=instance, task=task, horizon=horizon) as env_tape:
        tape_obs, _ = env_tape.reset(options={"state": tape_path})
        tape_frames = int(env_tape.unwrapped.game.tape.frames)

    # 2) Replay action-by-action from game_seed using events.jsonl
    with gym.make(ENV_ID, instance=instance, task=task, horizon=horizon) as env_replay:
        obs, info = env_replay.reset(options={"game_seed": int(meta["game_seed"])})
        replayed_frames = 0
        for idx, act in enumerate(actions):
            obs, _, term, trunc, info = env_replay.step(act)
            replayed_frames = int(info["frames"])
            if (term or trunc) and idx + 1 < len(actions):
                raise AssertionError(f"replay ended early at step {idx + 1}/{len(actions)}")

    if replayed_frames != tape_frames:
        raise AssertionError(f"frame count mismatch: replay={replayed_frames} vs tape={tape_frames}")
    if int(obs["length"]) != int(tape_obs["length"]):
        raise AssertionError(f"obs length mismatch: replay={obs['length']} vs tape={tape_obs['length']}")
    if not np.array_equal(obs["frame"], tape_obs["frame"]):
        raise AssertionError("visible-v3 frame bytes diverged between tape restore and events.jsonl replay")

    return {
        "verified": True,
        "game_seed": int(meta["game_seed"]),
        "steps": len(actions),
        "frames": replayed_frames,
        "obs_bytes": int(obs["length"]),
        "tape_check": tape.check,
    }
