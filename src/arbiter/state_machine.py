"""M1 Deterministic Arbiter state machine (MACRO / COMBAT / TAKEOVER / ESCALATE)."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Mapping, Any

from isaac_bridge import schema_v3 as V3

from .obs import RoomSnapshot, cell_center
from .protocol import (
    ActionMask,
    ArbiterEvent,
    ArbiterMode,
    CancelIntent,
    CombatAction,
    GoalIntent,
    GoalKind,
    Intent,
    MacroAction,
    MaskIntent,
    TakeoverIntent,
    compose_action,
    parse_intent,
)

CombatFn = Callable[[RoomSnapshot, GoalIntent | None], CombatAction]
MacroFn = Callable[[RoomSnapshot, GoalIntent | None, str | None], MacroAction]
TakeoverFn = Callable[[RoomSnapshot, TakeoverIntent], MacroAction]


@dataclass(frozen=True)
class ArbiterConfig:
    """Configuration for deterministic L0 arbitration."""

    combat_stall_timeout_frames: int = 360
    default_mask: ActionMask = field(default_factory=ActionMask)
    respect_mask_in_takeover: bool = False
    cell_arrival_px: float = 20.0
    frames_per_step: int = 4


@dataclass(frozen=True)
class ArbiterDecision:
    """Single-step arbitration output returned to the environment loop."""

    step: int
    frame: int
    action_code: int
    heads: tuple[int, int, int, int, int, int]
    mode: ArbiterMode
    prev_mode: ArbiterMode
    active_goal: GoalIntent | None
    mask: ActionMask
    takeover: TakeoverIntent | None
    escalate_reason: str | None
    events: tuple[ArbiterEvent, ...]


class Arbiter:
    """Deterministic per-step arbitration between L1 combat and L2 macro layers."""

    def __init__(self, config: ArbiterConfig | None = None) -> None:
        self.config = config or ArbiterConfig()
        self._step_idx: int = 0
        self._last_frame: int = 0
        self._mode: ArbiterMode = ArbiterMode.MACRO
        self._mask: ActionMask = self.config.default_mask
        self._active_goal: GoalIntent | None = None
        self._goal_start_frame: int = 0
        self._active_takeover: TakeoverIntent | None = None
        self._escalate_reason: str | None = None

        # Room & combat progress tracking
        self._room_id: tuple[int, ...] | None = None
        self._prev_room_clear: bool | None = None
        self._combat_enter_frame: int = 0
        self._last_progress_frame: int = 0
        self._best_enemy_count: int | None = None
        self._best_boss_hp: float | None = None
        self._pending_events: list[ArbiterEvent] = []

    @property
    def mode(self) -> ArbiterMode:
        return self._mode

    @property
    def mask(self) -> ActionMask:
        return self._mask

    @property
    def active_goal(self) -> GoalIntent | None:
        return self._active_goal

    @property
    def active_takeover(self) -> TakeoverIntent | None:
        return self._active_takeover

    @property
    def escalate_reason(self) -> str | None:
        return self._escalate_reason

    @property
    def step_idx(self) -> int:
        return self._step_idx

    def _emit(self, frame: int, kind: str, **data: Any) -> ArbiterEvent:
        ev = ArbiterEvent(step=self._step_idx, frame=frame, kind=kind, data=data)
        self._pending_events.append(ev)
        return ev

    def reset(self, snapshot: RoomSnapshot | None = None, *, frame: int = 0) -> list[ArbiterEvent]:
        self._step_idx = 0
        self._last_frame = int(frame)
        self._mask = self.config.default_mask
        self._active_goal = None
        self._goal_start_frame = int(frame)
        self._active_takeover = None
        self._escalate_reason = None
        self._pending_events = []

        if snapshot is not None:
            self._room_id = snapshot.room_id
            self._prev_room_clear = snapshot.room_clear
            self._mode = ArbiterMode.COMBAT if snapshot.in_combat else ArbiterMode.MACRO
            self._reset_combat_progress(snapshot, int(frame))
        else:
            self._room_id = None
            self._prev_room_clear = None
            self._mode = ArbiterMode.MACRO
            self._combat_enter_frame = int(frame)
            self._last_progress_frame = int(frame)
            self._best_enemy_count = None
            self._best_boss_hp = None

        self._emit(
            int(frame),
            "arbiter_reset",
            mode=self._mode.value,
            room_id=list(self._room_id) if self._room_id is not None else [],
            mask=self._mask.to_dict(),
        )
        return self._drain_events()

    def _drain_events(self) -> list[ArbiterEvent]:
        out = self._pending_events
        self._pending_events = []
        return out

    def _reset_combat_progress(self, snapshot: RoomSnapshot, frame: int) -> None:
        self._combat_enter_frame = frame
        self._last_progress_frame = frame
        self._best_enemy_count = len(snapshot.active_enemies)
        self._best_boss_hp = snapshot.boss_hp_sum

    def submit_intent(self, intent: Intent | Mapping[str, Any], *, frame: int | None = None) -> list[ArbiterEvent]:
        """Submit an L2/external intervention intent (goal/mask/takeover/cancel)."""
        parsed = parse_intent(intent)
        f = self._last_frame if frame is None else int(frame)
        self._emit(f, "intent_received", intent=parsed.to_dict())

        if isinstance(parsed, MaskIntent):
            self._mask = parsed.to_mask()
            self._emit(f, "mask_updated", mask=self._mask.to_dict())

        elif isinstance(parsed, GoalIntent):
            if self._active_goal is not None:
                self._emit(f, "goal_replaced", previous=self._active_goal.to_dict())
            self._active_goal = parsed
            self._goal_start_frame = f
            if self._mode == ArbiterMode.ESCALATE:
                self._escalate_reason = None
                self._last_progress_frame = f
                self._emit(f, "escalation_resolved", by="goal")

        elif isinstance(parsed, TakeoverIntent):
            self._active_takeover = parsed
            if self._mode == ArbiterMode.ESCALATE:
                self._escalate_reason = None
                self._emit(f, "escalation_resolved", by="takeover")

        elif isinstance(parsed, CancelIntent):
            cancelled: list[str] = []
            if self._active_goal is not None and parsed.id in ("*", "goal", self._active_goal.id):
                cancelled.append("goal")
                self._emit(f, "goal_cancelled", goal=self._active_goal.to_dict())
                self._active_goal = None
            if self._active_takeover is not None and parsed.id in ("*", "takeover", self._active_takeover.id):
                cancelled.append("takeover")
                self._emit(f, "takeover_ended", reason="cancelled", source=self._active_takeover.source)
                self._active_takeover = None
            if self._mode == ArbiterMode.ESCALATE and parsed.id in ("*", "escalate"):
                cancelled.append("escalate")
                self._escalate_reason = None
                self._last_progress_frame = f
                self._emit(f, "escalation_resolved", by="cancel")
            self._emit(f, "cancel_applied", target=parsed.id, cancelled=cancelled)

        return list(self._pending_events)

    def _goal_reached(self, goal: GoalIntent, snapshot: RoomSnapshot, room_changed: bool) -> bool:
        if goal.kind == GoalKind.CLEAR:
            return snapshot.room_clear and len(snapshot.active_enemies) == 0
        if goal.kind == GoalKind.GOTO_DOOR:
            return room_changed
        if goal.kind == GoalKind.GOTO_CELL:
            if snapshot.player is None or goal.target is None:
                return False
            tcol, trow = goal.target
            if (snapshot.player.col, snapshot.player.row) == (tcol, trow):
                return True
            tx, ty = cell_center(tcol, trow)
            return math.hypot(snapshot.player.x - tx, snapshot.player.y - ty) <= self.config.cell_arrival_px
        return False

    def _update_combat_progress(self, snapshot: RoomSnapshot, frame: int) -> bool:
        """Return True if combat stalled beyond timeout."""
        cur_enemies = len(snapshot.active_enemies)
        cur_boss_hp = snapshot.boss_hp_sum
        progressed = False

        if self._best_enemy_count is None or cur_enemies < self._best_enemy_count:
            self._best_enemy_count = cur_enemies
            progressed = True
        elif cur_enemies > self._best_enemy_count:
            # New wave/split spawned: update watermark without claiming progress
            self._best_enemy_count = cur_enemies

        if self._best_boss_hp is None:
            self._best_boss_hp = cur_boss_hp
        elif cur_boss_hp < self._best_boss_hp - 1e-4:
            self._best_boss_hp = cur_boss_hp
            progressed = True
        elif cur_boss_hp > self._best_boss_hp:
            self._best_boss_hp = cur_boss_hp

        if progressed:
            self._last_progress_frame = frame

        return (
            self.config.combat_stall_timeout_frames > 0
            and (frame - self._last_progress_frame) >= self.config.combat_stall_timeout_frames
        )

    def needs_macro_decision(self, snapshot: RoomSnapshot) -> str | None:
        """Advisory hook telling the outer loop when L2 macro should be queried."""
        if snapshot.dead:
            return None
        if self._mode == ArbiterMode.TAKEOVER:
            return None
        if self._mode == ArbiterMode.ESCALATE:
            return "escalate"
        if not snapshot.in_combat and self._active_goal is None:
            return "macro_idle"
        return None

    def step(
        self,
        snapshot: RoomSnapshot,
        *,
        frame: int | None = None,
        combat_fn: CombatFn,
        macro_fn: MacroFn,
        takeover_fn: TakeoverFn | None = None,
    ) -> ArbiterDecision:
        """Advance state machine by one decision step and return composed action."""
        f = (self._last_frame + self.config.frames_per_step) if frame is None else int(frame)
        self._last_frame = f
        prev_mode = self._mode

        # 1) Detect room transition and room clear
        room_changed = self._room_id is not None and snapshot.room_id != self._room_id and bool(snapshot.room_id)
        if room_changed:
            self._emit(
                f,
                "room_changed",
                from_room=list(self._room_id) if self._room_id else [],
                to_room=list(snapshot.room_id),
                room_clear=snapshot.room_clear,
                enemies=len(snapshot.active_enemies),
            )
            self._room_id = snapshot.room_id
            self._reset_combat_progress(snapshot, f)
            if self._mode == ArbiterMode.ESCALATE:
                self._escalate_reason = None
                self._emit(f, "escalation_resolved", by="room_changed")
        elif self._room_id is None and snapshot.room_id:
            self._room_id = snapshot.room_id

        if self._prev_room_clear is False and snapshot.room_clear and not room_changed:
            self._emit(f, "room_cleared", room_id=list(snapshot.room_id))
        self._prev_room_clear = snapshot.room_clear

        # 2) Check Takeover frame expiry
        if self._active_takeover is not None and self._active_takeover.until_frame is not None:
            if f >= self._active_takeover.until_frame:
                self._emit(
                    f,
                    "takeover_ended",
                    reason="frame_reached",
                    source=self._active_takeover.source,
                    until=self._active_takeover.until,
                )
                self._active_takeover = None

        # 3) Check active goal completion / room-change invalidation / timeout
        if self._active_goal is not None:
            goal = self._active_goal
            if self._goal_reached(goal, snapshot, room_changed):
                self._emit(f, "goal_completed", goal=goal.to_dict())
                self._active_goal = None
            elif room_changed and goal.kind in (GoalKind.GOTO_CELL, GoalKind.CLEAR):
                self._emit(f, "goal_invalidated", reason="room_changed", goal=goal.to_dict())
                self._active_goal = None
            elif goal.timeout_frames is not None and (f - self._goal_start_frame) >= goal.timeout_frames:
                if goal.kind == GoalKind.HOLD:
                    self._emit(f, "goal_completed", goal=goal.to_dict(), reason="hold_duration_elapsed")
                    self._active_goal = None
                else:
                    self._emit(
                        f,
                        "goal_timeout",
                        goal=goal.to_dict(),
                        elapsed_frames=f - self._goal_start_frame,
                    )
                    self._active_goal = None
                    self._escalate_reason = "goal_timeout"
                    self._mode = ArbiterMode.ESCALATE

        # 4) Compute target ArbiterMode
        if self._active_takeover is not None:
            next_mode = ArbiterMode.TAKEOVER
        elif self._escalate_reason is not None:
            next_mode = ArbiterMode.ESCALATE
        elif snapshot.in_combat:
            if prev_mode != ArbiterMode.COMBAT:
                self._reset_combat_progress(snapshot, f)
            stalled = self._update_combat_progress(snapshot, f)
            if stalled:
                self._escalate_reason = "combat_stall"
                self._emit(
                    f,
                    "combat_stalled",
                    stall_frames=f - self._last_progress_frame,
                    enemies=len(snapshot.active_enemies),
                )
                next_mode = ArbiterMode.ESCALATE
            else:
                next_mode = ArbiterMode.COMBAT
        else:
            next_mode = ArbiterMode.MACRO

        if next_mode != prev_mode:
            self._emit(
                f,
                "mode_changed",
                from_mode=prev_mode.value,
                to_mode=next_mode.value,
                reason=self._escalate_reason or ("takeover" if next_mode == ArbiterMode.TAKEOVER else "auto"),
            )
        self._mode = next_mode

        # 5) Query owning controller and compose 6-head action
        if snapshot.dead:
            code, heads = compose_action(0, 0, 0, 0, 0, 0, mask=self._mask, apply_mask=True)
        elif self._mode == ArbiterMode.TAKEOVER:
            assert self._active_takeover is not None
            act = takeover_fn(snapshot, self._active_takeover) if takeover_fn is not None else MacroAction()
            code, heads = compose_action(
                *act.as_tuple(),
                mask=self._mask,
                apply_mask=self.config.respect_mask_in_takeover,
            )
        elif self._mode == ArbiterMode.COMBAT:
            c_act = combat_fn(snapshot, self._active_goal)
            if not isinstance(c_act, CombatAction):
                raise TypeError(f"combat_fn must return CombatAction, got {type(c_act).__name__}")
            # In COMBAT, v1 combat layer only drives move & shoot; utility heads stay 0 (or masked).
            code, heads = compose_action(
                c_act.move,
                c_act.shoot,
                0,
                0,
                0,
                0,
                mask=self._mask,
                apply_mask=True,
            )
        elif self._mode == ArbiterMode.MACRO:
            m_act = macro_fn(snapshot, self._active_goal, None)
            if not isinstance(m_act, MacroAction):
                raise TypeError(f"macro_fn must return MacroAction, got {type(m_act).__name__}")
            code, heads = compose_action(
                *m_act.as_tuple(),
                mask=self._mask,
                apply_mask=True,
            )
        else:  # ArbiterMode.ESCALATE
            m_act = macro_fn(snapshot, self._active_goal, self._escalate_reason)
            if not isinstance(m_act, MacroAction):
                raise TypeError(f"macro_fn must return MacroAction, got {type(m_act).__name__}")
            code, heads = compose_action(
                *m_act.as_tuple(),
                mask=self._mask,
                apply_mask=True,
            )

        events = tuple(self._drain_events())
        decision = ArbiterDecision(
            step=self._step_idx,
            frame=f,
            action_code=code,
            heads=heads,
            mode=self._mode,
            prev_mode=prev_mode,
            active_goal=self._active_goal,
            mask=self._mask,
            takeover=self._active_takeover,
            escalate_reason=self._escalate_reason,
            events=events,
        )
        self._step_idx += 1
        return decision
