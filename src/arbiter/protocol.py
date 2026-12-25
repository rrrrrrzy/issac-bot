"""M1 Arbiter protocol: modes, intervention intents, action heads, and validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Mapping, Tuple, Union

from isaac_bridge.schema_v3 import CANVAS_H, CANVAS_W, HEAD_SIZES, action_code, action_of_code


class ArbiterMode(str, Enum):
    MACRO = "MACRO"
    COMBAT = "COMBAT"
    TAKEOVER = "TAKEOVER"
    ESCALATE = "ESCALATE"


class GoalKind(str, Enum):
    CLEAR = "clear"
    GOTO_CELL = "goto_cell"
    GOTO_DOOR = "goto_door"
    HOLD = "hold"


class CombatStyle(str, Enum):
    """Tactical risk/speed profile selectable by L2 macro layer or external caller."""

    STEADY = "steady"
    SPEEDRUN = "speedrun"


def _check_head(name: str, value: int, limit: int) -> int:
    if isinstance(value, bool):
        value = int(value)
    if not isinstance(value, int) or not (0 <= value < limit):
        raise ValueError(f"action head {name!r} must be in [0, {limit}), got {value!r}")
    return value


@dataclass(frozen=True)
class CombatAction:
    """L1 combat policy output (v1 scope: move 9 x shoot 5 = 45 actions)."""

    move: int = 0
    shoot: int = 0

    def __post_init__(self) -> None:
        _check_head("move", self.move, HEAD_SIZES[0])
        _check_head("shoot", self.shoot, HEAD_SIZES[1])


@dataclass(frozen=True)
class MacroAction:
    """L2 macro executor / takeover output across all 6 action heads."""

    move: int = 0
    shoot: int = 0
    bomb: int = 0
    item: int = 0
    pill: int = 0
    drop: int = 0

    def __post_init__(self) -> None:
        _check_head("move", self.move, HEAD_SIZES[0])
        _check_head("shoot", self.shoot, HEAD_SIZES[1])
        _check_head("bomb", self.bomb, HEAD_SIZES[2])
        _check_head("item", self.item, HEAD_SIZES[3])
        _check_head("pill", self.pill, HEAD_SIZES[4])
        _check_head("drop", self.drop, HEAD_SIZES[5])

    def as_tuple(self) -> Tuple[int, int, int, int, int, int]:
        return (self.move, self.shoot, self.bomb, self.item, self.pill, self.drop)


@dataclass(frozen=True)
class ActionMask:
    """Per-head permission mask for utility heads. False forces the head to 0."""

    bomb: bool = False
    item: bool = False
    pill: bool = False
    drop: bool = False

    def __post_init__(self) -> None:
        for name in ("bomb", "item", "pill", "drop"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"mask field {name!r} must be bool, got {getattr(self, name)!r}")

    def to_dict(self) -> dict[str, bool]:
        return {
            "bomb": self.bomb,
            "item": self.item,
            "pill": self.pill,
            "drop": self.drop,
        }


@dataclass(frozen=True)
class GoalIntent:
    """Low-frequency objective issued by L2 macro layer or external caller."""

    kind: GoalKind
    target: Tuple[int, int] | None = None
    timeout_frames: int | None = 180
    id: str = ""
    style: CombatStyle = CombatStyle.STEADY

    def __post_init__(self) -> None:
        if not isinstance(self.kind, GoalKind):
            object.__setattr__(self, "kind", GoalKind(self.kind))
        if not isinstance(self.style, CombatStyle):
            object.__setattr__(self, "style", CombatStyle(self.style))
        if self.kind in (GoalKind.GOTO_CELL, GoalKind.GOTO_DOOR):
            if self.target is None or len(self.target) != 2:
                raise ValueError(f"goal kind {self.kind.value!r} requires target=[col, row]")
            col, row = self.target
            if isinstance(col, bool) or isinstance(row, bool) or not (
                isinstance(col, int) and isinstance(row, int)
            ):
                raise ValueError(f"goal target coordinates must be ints, got {self.target!r}")
            if not (0 <= col < CANVAS_W and 0 <= row < CANVAS_H):
                raise ValueError(
                    f"goal target {(col, row)} outside canvas (0..{CANVAS_W - 1}, 0..{CANVAS_H - 1})"
                )
            object.__setattr__(self, "target", (col, row))
        elif self.target is not None:
            if len(self.target) != 2:
                raise ValueError(f"goal target must be [col, row] or None, got {self.target!r}")
            col, row = int(self.target[0]), int(self.target[1])
            object.__setattr__(self, "target", (col, row))

        if self.timeout_frames is not None:
            if isinstance(self.timeout_frames, bool) or not isinstance(self.timeout_frames, int):
                raise ValueError(f"timeout_frames must be int or None, got {self.timeout_frames!r}")
            if self.timeout_frames <= 0:
                raise ValueError(f"timeout_frames must be positive, got {self.timeout_frames}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "goal",
            "kind": self.kind.value,
            "target": list(self.target) if self.target is not None else None,
            "timeout_frames": self.timeout_frames,
        }
        if self.style != CombatStyle.STEADY:
            out["style"] = self.style.value
        if self.id:
            out["id"] = self.id
        return out


@dataclass(frozen=True)
class MaskIntent:
    """Update utility-head action masks."""

    bomb: bool = False
    item: bool = False
    pill: bool = False
    drop: bool = False
    id: str = ""

    def __post_init__(self) -> None:
        for name in ("bomb", "item", "pill", "drop"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"mask field {name!r} must be bool, got {getattr(self, name)!r}")

    def to_mask(self) -> ActionMask:
        return ActionMask(bomb=self.bomb, item=self.item, pill=self.pill, drop=self.drop)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "mask",
            "bomb": self.bomb,
            "item": self.item,
            "pill": self.pill,
            "drop": self.drop,
        }
        if self.id:
            out["id"] = self.id
        return out


@dataclass(frozen=True)
class TakeoverIntent:
    """Hard control preemption by an external controller (human or LLM)."""

    source: Literal["llm", "human"]
    until: str = "release"
    id: str = ""

    def __post_init__(self) -> None:
        if self.source not in ("llm", "human"):
            raise ValueError(f"takeover source must be 'llm' or 'human', got {self.source!r}")
        if self.until != "release":
            if not isinstance(self.until, str) or not self.until.startswith("frame:"):
                raise ValueError(f"takeover until must be 'release' or 'frame:N', got {self.until!r}")
            raw_frame = self.until[len("frame:") :]
            if not raw_frame.isdigit():
                raise ValueError(f"takeover until frame must be non-negative int, got {self.until!r}")

    @property
    def until_frame(self) -> int | None:
        if self.until == "release":
            return None
        return int(self.until[len("frame:") :])

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "takeover",
            "source": self.source,
            "until": self.until,
        }
        if self.id:
            out["id"] = self.id
        return out


@dataclass(frozen=True)
class CancelIntent:
    """Cancel an active intent by id, or 'goal' / 'takeover' / '*'."""

    id: str = "*"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"cancel id must be a non-empty string, got {self.id!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"type": "cancel", "id": self.id}


Intent = Union[GoalIntent, MaskIntent, TakeoverIntent, CancelIntent]


def parse_intent(data: Mapping[str, Any] | Intent) -> Intent:
    """Parse and validate an intervention intent dictionary."""
    if isinstance(data, (GoalIntent, MaskIntent, TakeoverIntent, CancelIntent)):
        return data
    if not isinstance(data, Mapping):
        raise ValueError(f"intent must be a mapping, got {type(data).__name__}")
    kind = data.get("type")
    if kind == "goal":
        target = data.get("target")
        if target is not None:
            if not isinstance(target, (list, tuple)) or len(target) != 2:
                raise ValueError(f"goal target must be [col, row], got {target!r}")
            target = (target[0], target[1])
        return GoalIntent(
            kind=GoalKind(data["kind"]),
            target=target,
            timeout_frames=data.get("timeout_frames", 180),
            id=str(data.get("id", "")),
            style=CombatStyle(data.get("style", CombatStyle.STEADY.value)),
        )
    if kind == "mask":
        return MaskIntent(
            bomb=data.get("bomb", False),
            item=data.get("item", False),
            pill=data.get("pill", False),
            drop=data.get("drop", False),
            id=str(data.get("id", "")),
        )
    if kind == "takeover":
        return TakeoverIntent(
            source=data["source"],
            until=data.get("until", "release"),
            id=str(data.get("id", "")),
        )
    if kind == "cancel":
        return CancelIntent(id=data.get("id", "*"))
    raise ValueError(f"unknown intent type: {kind!r}")


def compose_action(
    move: int = 0,
    shoot: int = 0,
    bomb: int = 0,
    item: int = 0,
    pill: int = 0,
    drop: int = 0,
    *,
    mask: ActionMask | None = None,
    apply_mask: bool = True,
) -> Tuple[int, Tuple[int, int, int, int, int, int]]:
    """Validate, mask utility heads, and encode into AIsaac Discrete(720) code."""
    m = _check_head("move", move, HEAD_SIZES[0])
    s = _check_head("shoot", shoot, HEAD_SIZES[1])
    b = _check_head("bomb", bomb, HEAD_SIZES[2])
    i = _check_head("item", item, HEAD_SIZES[3])
    p = _check_head("pill", pill, HEAD_SIZES[4])
    d = _check_head("drop", drop, HEAD_SIZES[5])

    if apply_mask and mask is not None:
        if not mask.bomb:
            b = 0
        if not mask.item:
            i = 0
        if not mask.pill:
            p = 0
        if not mask.drop:
            d = 0

    code = int(action_code(m, s, b, i, p, d))
    heads = (m, s, b, i, p, d)
    if action_of_code(code) != heads:  # sanity guard
        raise RuntimeError(f"action_code bijection mismatch: {code} -> {action_of_code(code)} != {heads}")
    return code, heads


@dataclass(frozen=True)
class ArbiterEvent:
    """Single structured arbitration event emitted on a step or intent submission."""

    step: int
    frame: int
    kind: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "frame": self.frame,
            "kind": self.kind,
            "data": self.data,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ArbiterEvent":
        return cls(
            step=int(raw["step"]),
            frame=int(raw["frame"]),
            kind=str(raw["kind"]),
            data=dict(raw.get("data", {})),
        )
