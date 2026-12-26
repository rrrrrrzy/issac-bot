"""Real-time local play controller supporting AUTO, COMBAT_ONLY, and MANUAL modes."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Mapping, Protocol

from arbiter import (
    Arbiter,
    ArbiterConfig,
    ArbiterMode,
    CombatAction,
    CombatStyle,
    EventLog,
    GoalIntent,
    GoalKind,
    MacroAction,
    MaskIntent,
    RoomSnapshot,
    decode_v3_dict,
)
from arbiter.stubs import ScriptedMacroPolicy

from .v3_builder import build_v3_frame


class ControlMode(str, Enum):
    """User-selectable live control mode (switchable via F6 hotkey or terminal)."""

    AUTO = "auto"            # Full floor: Arbiter + RL combat + ScriptedMacroPolicy door navigation
    COMBAT_ONLY = "combat"   # Player explores manually; RL takes over move/shoot inside combat rooms
    MANUAL = "manual"        # AI paused; human has 100% native control


class CombatController(Protocol):
    def reset(self) -> None: ...
    def act(self, snapshot: RoomSnapshot, active_goal: GoalIntent | None) -> CombatAction: ...


@dataclass
class SessionStats:
    """Live telemetry accumulated across the local play session."""

    steps: int = 0
    ai_active_steps: int = 0
    rooms_visited: set[tuple[int, ...]] = field(default_factory=set)
    rooms_cleared: set[tuple[int, ...]] = field(default_factory=set)
    infer_ms_ema: float = 0.0
    last_room_key: tuple[int, ...] | None = None
    last_in_combat: bool = False
    last_mode_tag: str = "MANUAL"


class LocalPlayController:
    """Bridges live Lua game frames to trained RLCombatPolicy + M1 Arbiter."""

    def __init__(
        self,
        combat_policy: CombatController,
        *,
        macro_policy: ScriptedMacroPolicy | None = None,
        mode: ControlMode = ControlMode.AUTO,
        style: CombatStyle = CombatStyle.STEADY,
        combat_stall_timeout_frames: int = 360,
        door_timeout_frames: int = 240,
        record_events: bool = False,
    ) -> None:
        self.combat_policy = combat_policy
        self.macro_policy = macro_policy or ScriptedMacroPolicy(door_timeout_frames=door_timeout_frames)
        self.arbiter = Arbiter(ArbiterConfig(combat_stall_timeout_frames=combat_stall_timeout_frames))
        self.mode: ControlMode = mode
        self.style: CombatStyle = style
        self.custom_goal: GoalIntent | None = None
        self.event_log: EventLog | None = EventLog() if record_events else None
        self.stats = SessionStats()

        self._sync_policy_style()
        self._last_run_id: int | None = None
        self._last_frame: int = -1
        self._last_hotkey_seq: int = -1
        self._arbiter_initialized: bool = False
        self._combat_was_active: bool = False

    def _sync_policy_style(self) -> None:
        if hasattr(self.combat_policy, "default_style"):
            setattr(self.combat_policy, "default_style", self.style)

    def set_mode(self, mode: ControlMode) -> None:
        if mode != self.mode:
            self.mode = mode
            self._combat_was_active = False
            if mode == ControlMode.MANUAL:
                self.custom_goal = None

    def set_style(self, style: CombatStyle) -> None:
        self.style = style
        self._sync_policy_style()
        if self.custom_goal is not None:
            self.custom_goal = GoalIntent(
                kind=self.custom_goal.kind,
                target=self.custom_goal.target,
                timeout_frames=self.custom_goal.timeout_frames,
                id=self.custom_goal.id,
                style=style,
            )

    def set_deterministic(self, deterministic: bool) -> None:
        if hasattr(self.combat_policy, "deterministic"):
            setattr(self.combat_policy, "deterministic", bool(deterministic))

    def set_goal(self, goal: GoalIntent | None, *, frame: int | None = None) -> None:
        """Set or clear an explicit combat goal (clear / goto_cell / hold)."""
        self.custom_goal = goal
        if self._arbiter_initialized:
            if goal is None:
                self.arbiter.submit_intent({"type": "cancel", "id": "goal"}, frame=frame)
            else:
                self.arbiter.submit_intent(goal, frame=frame)

    def reset_run(self, snap: RoomSnapshot | None = None, *, frame: int = 0) -> None:
        self.combat_policy.reset()
        self.macro_policy.reset()
        self.arbiter.reset(snap, frame=frame)
        self.arbiter.submit_intent(
            MaskIntent(bomb=False, item=False, pill=False, drop=False, id="local_v1_mask"),
            frame=frame,
        )
        self._arbiter_initialized = True
        self._combat_was_active = False
        self.custom_goal = None
        self.stats.last_room_key = None
        self.stats.last_in_combat = False

    def _apply_ingame_hotkeys(self, raw: Mapping[str, Any]) -> list[str]:
        notices: list[str] = []
        hk_seq = int(raw.get("hotkey_seq", 0))
        if hk_seq <= self._last_hotkey_seq:
            return notices
        self._last_hotkey_seq = hk_seq

        req_mode = raw.get("req_mode")
        if isinstance(req_mode, str) and req_mode in (m.value for m in ControlMode):
            new_mode = ControlMode(req_mode)
            if new_mode != self.mode:
                self.set_mode(new_mode)
                notices.append(f"in-game hotkey -> mode={new_mode.value}")

        req_style = raw.get("req_style")
        if isinstance(req_style, str) and req_style in (s.value for s in CombatStyle):
            new_style = CombatStyle(req_style)
            if new_style != self.style:
                self.set_style(new_style)
                notices.append(f"in-game hotkey -> style={new_style.value}")
        return notices

    def _room_key(self, raw: Mapping[str, Any], snap: RoomSnapshot) -> tuple[int, ...]:
        if snap.room_id:
            return (int(raw.get("stage", 1)),) + snap.room_id
        return (int(raw.get("stage", 1)), int(raw.get("here", -1)))

    def process_raw_state(self, raw: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Process one live Lua frame and return `(action_payload, status_notices)`."""
        t0 = time.perf_counter()
        seq = int(raw.get("seq", 0))
        run_id = int(raw.get("run_id", 0))
        game_frame = int(raw.get("frame", 0))
        notices = self._apply_ingame_hotkeys(raw)

        v3_dict = build_v3_frame(raw)
        snap = decode_v3_dict(v3_dict)

        # Detect new run / restart / rewind
        new_run = (
            not self._arbiter_initialized
            or (self._last_run_id is not None and run_id != self._last_run_id)
            or (self._last_frame >= 0 and game_frame < self._last_frame)
        )
        if new_run:
            self.reset_run(snap, frame=game_frame)
            notices.append(f"new run detected (run_id={run_id}, frame={game_frame})")
        self._last_run_id = run_id
        self._last_frame = game_frame

        # Track room visits & resets (works even under Curse of the Lost via stage+here fallback)
        rkey = self._room_key(raw, snap)
        room_changed = self.stats.last_room_key is not None and rkey != self.stats.last_room_key
        if room_changed:
            if self.custom_goal is not None:
                self.custom_goal = None
            if hasattr(self.combat_policy, "reset") and not snap.room_id:
                # If minimap hidden by Curse of the Lost, explicitly reset RNN hidden state on room change
                self.combat_policy.reset()
        self.stats.last_room_key = rkey
        if rkey not in self.stats.rooms_visited and not snap.dead:
            self.stats.rooms_visited.add(rkey)
        if self.stats.last_in_combat and not snap.in_combat and not room_changed and not snap.dead:
            self.stats.rooms_cleared.add(rkey)
            notices.append(f"room cleared (stage={raw.get('stage', '?')}, cleared={len(self.stats.rooms_cleared)})")
        self.stats.last_in_combat = snap.in_combat

        # Bind raw v3 frame if combat policy is RLCombatPolicy
        if hasattr(self.combat_policy, "bind_obs"):
            self.combat_policy.bind_obs(v3_dict)  # type: ignore[attr-defined]

        # Do not inject inputs while dead, paused, or controls disabled (transitions / item pickup)
        controls_ok = (not snap.dead) and (snap.player is not None) and snap.player.controls_enabled
        paused = bool(raw.get("paused", False))

        move = shoot = bomb = item = pill = drop = 0
        active = False
        control_utility = False
        hud_substate = "WAIT"

        if not controls_ok or paused or self.mode == ControlMode.MANUAL:
            hud_substate = "DEAD" if snap.dead else ("PAUSE" if paused else "MANUAL")
            if self._combat_was_active:
                self.combat_policy.reset()
                self._combat_was_active = False

        elif self.mode == ControlMode.COMBAT_ONLY:
            if snap.in_combat:
                eff_goal = self.custom_goal or GoalIntent(
                    kind=GoalKind.CLEAR,
                    target=None,
                    timeout_frames=None,
                    style=self.style,
                )
                c_act = self.combat_policy.act(snap, eff_goal)
                move, shoot = c_act.move, c_act.shoot
                active = True
                self._combat_was_active = True
                hud_substate = f"COMBAT({len(snap.active_enemies)}e)"
            else:
                if self._combat_was_active:
                    self.combat_policy.reset()
                    self._combat_was_active = False
                hud_substate = "CLEAR->HUMAN"

        else:  # ControlMode.AUTO
            if self.arbiter.needs_macro_decision(snap) is not None:
                for intent in self.macro_policy.plan_intents(
                    snap,
                    self.arbiter.active_goal,
                    self.arbiter.escalate_reason,
                ):
                    self.arbiter.submit_intent(intent, frame=game_frame)

            def _combat_with_style(s: RoomSnapshot, g: GoalIntent | None) -> CombatAction:
                eff_g = g
                if eff_g is None:
                    eff_g = GoalIntent(kind=GoalKind.CLEAR, target=None, timeout_frames=None, style=self.style)
                elif eff_g.style != self.style:
                    eff_g = GoalIntent(
                        kind=eff_g.kind,
                        target=eff_g.target,
                        timeout_frames=eff_g.timeout_frames,
                        id=eff_g.id,
                        style=self.style,
                    )
                return self.combat_policy.act(s, eff_g)

            decision = self.arbiter.step(
                snap,
                frame=game_frame,
                combat_fn=_combat_with_style,
                macro_fn=self.macro_policy.act,
                takeover_fn=lambda _s, _t: MacroAction(),
            )
            if self.event_log is not None:
                self.event_log.append(decision, snap)

            move, shoot, bomb, item, pill, drop = decision.heads
            active = True
            control_utility = any(
                (decision.mask.bomb, decision.mask.item, decision.mask.pill, decision.mask.drop)
            )
            self._combat_was_active = decision.mode == ArbiterMode.COMBAT
            if decision.mode == ArbiterMode.COMBAT:
                hud_substate = f"COMBAT({len(snap.active_enemies)}e)"
            else:
                hud_substate = decision.mode.value

        infer_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.steps += 1
        if active:
            self.stats.ai_active_steps += 1
        self.stats.infer_ms_ema = (
            infer_ms if self.stats.steps == 1 else 0.85 * self.stats.infer_ms_ema + 0.15 * infer_ms
        )
        self.stats.last_mode_tag = hud_substate

        goal_desc = ""
        active_goal = self.custom_goal or (self.arbiter.active_goal if self.mode == ControlMode.AUTO else None)
        if active_goal is not None:
            tgt = f"@{active_goal.target[0]},{active_goal.target[1]}" if active_goal.target else ""
            goal_desc = f"{active_goal.kind.value}{tgt}"

        status_line = f"{self.mode.value.upper()} | {self.style.value.upper()} | {hud_substate}"
        if goal_desc:
            status_line += f" | {goal_desc}"

        payload = {
            "seq": seq,
            "game_frame": game_frame,
            "active": active,
            "control_utility": control_utility,
            "mode": self.mode.value,
            "style": self.style.value,
            "move": int(move),
            "shoot": int(shoot),
            "bomb": int(bomb),
            "item": int(item),
            "pill": int(pill),
            "drop": int(drop),
            "infer_ms": round(infer_ms, 2),
            "status": status_line,
        }
        return payload, notices
