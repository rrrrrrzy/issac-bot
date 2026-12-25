"""Unit tests for arbiter.state_machine: modes, transitions, masking, escalation, takeover."""
import numpy as np

from arbiter.obs import DoorInfo, EntityInfo, PlayerState, RoomSnapshot
from arbiter.protocol import (
    ActionMask,
    ArbiterMode,
    CancelIntent,
    CombatAction,
    GoalIntent,
    GoalKind,
    MacroAction,
    MaskIntent,
    TakeoverIntent,
)
from arbiter.state_machine import Arbiter, ArbiterConfig


def make_snapshot(
    *,
    room_id=(84,),
    room_clear=True,
    enemies=0,
    boss_hp=0.0,
    px=300.0,
    py=180.0,
    doors=(),
) -> RoomSnapshot:
    gw, gh = 15, 9
    walkable = np.zeros((gh, gw), dtype=bool)
    walkable[1 : gh - 1, 1 : gw - 1] = True
    player = PlayerState(
        x=px,
        y=py,
        vx=0.0,
        vy=0.0,
        col=int(px // 40),
        row=int(py // 40),
        hearts=6.0,
        max_hearts=6.0,
        soul=0.0,
        coins=0,
        bombs=1,
        keys=0,
        can_fly=False,
        invulnerable=False,
        controls_enabled=True,
        dead=False,
        stage=1,
        room_type=1,
        grid_w=gw,
        grid_h=gh,
    )
    ent_list = tuple(
        EntityInfo(
            entity_type=10,
            variant=0,
            subtype=0,
            x=420.0,
            y=180.0,
            vx=0.0,
            vy=0.0,
            size=13.0,
            collision_damage=1.0,
            kind=7,
            npc_flags=(1 | 2 | 8 | (4 if boss_hp > 0 else 0)),
            boss_hp=boss_hp,
        )
        for _ in range(enemies)
    )
    return RoomSnapshot(
        dead=False,
        player=player,
        room_id=room_id,
        room_clear=room_clear,
        grid_w=gw,
        grid_h=gh,
        walkable=walkable,
        doors=tuple(doors),
        enemies=ent_list,
        projectiles=(),
        pickups=(),
        minimap=(),
    )


def test_default_handoff_macro_combat_macro_and_goal_completion():
    arb = Arbiter(ArbiterConfig(combat_stall_timeout_frames=120))
    s_start = make_snapshot(room_id=(84,), room_clear=True, enemies=0)
    arb.reset(s_start, frame=0)
    assert arb.mode == ArbiterMode.MACRO

    # Macro issues goto_door to right door (14, 4)
    arb.submit_intent(GoalIntent(kind=GoalKind.GOTO_DOOR, target=(14, 4), timeout_frames=80, id="d1"), frame=0)
    dec0 = arb.step(
        s_start,
        frame=0,
        combat_fn=lambda s, g: CombatAction(1, 1),
        macro_fn=lambda s, g, r: MacroAction(move=3, shoot=0, bomb=1),  # bomb must be masked to 0
    )
    assert dec0.mode == ArbiterMode.MACRO
    assert dec0.heads == (3, 0, 0, 0, 0, 0)  # bomb masked out by default v1 mask

    # Enter room 85 with 2 enemies -> goal_completed + room_changed + MACRO -> COMBAT
    s_fight = make_snapshot(room_id=(85,), room_clear=False, enemies=2)
    dec1 = arb.step(
        s_fight,
        frame=4,
        combat_fn=lambda s, g: CombatAction(move=7, shoot=2),
        macro_fn=lambda s, g, r: MacroAction(move=0),
    )
    assert dec1.mode == ArbiterMode.COMBAT
    assert dec1.heads == (7, 2, 0, 0, 0, 0)
    assert arb.active_goal is None
    kinds = [e.kind for e in dec1.events]
    assert "room_changed" in kinds
    assert "goal_completed" in kinds
    assert "mode_changed" in kinds

    # Clear room 85 -> room_cleared + COMBAT -> MACRO
    s_clear = make_snapshot(room_id=(85,), room_clear=True, enemies=0)
    dec2 = arb.step(
        s_clear,
        frame=8,
        combat_fn=lambda s, g: CombatAction(move=1, shoot=1),
        macro_fn=lambda s, g, r: MacroAction(move=5, shoot=0),
    )
    assert dec2.mode == ArbiterMode.MACRO
    assert dec2.heads == (5, 0, 0, 0, 0, 0)
    assert any(e.kind == "room_cleared" for e in dec2.events)


def test_combat_stall_triggers_escalate_and_recovery():
    arb = Arbiter(ArbiterConfig(combat_stall_timeout_frames=20))
    s_fight = make_snapshot(room_id=(85,), room_clear=False, enemies=2)
    arb.reset(s_fight, frame=0)

    # Progress (enemy drops 2 -> 1 at frame 12) resets stall timer
    d1 = arb.step(s_fight, frame=8, combat_fn=lambda s, g: CombatAction(3, 2), macro_fn=lambda s, g, r: MacroAction())
    assert d1.mode == ArbiterMode.COMBAT
    s_one = make_snapshot(room_id=(85,), room_clear=False, enemies=1)
    d2 = arb.step(s_one, frame=12, combat_fn=lambda s, g: CombatAction(3, 2), macro_fn=lambda s, g, r: MacroAction())
    assert d2.mode == ArbiterMode.COMBAT

    # No progress from frame 12 -> 32 (>= 20 frames) triggers ESCALATE
    d3 = arb.step(s_one, frame=32, combat_fn=lambda s, g: CombatAction(3, 2), macro_fn=lambda s, g, r: MacroAction(move=1))
    assert d3.mode == ArbiterMode.ESCALATE
    assert d3.escalate_reason == "combat_stall"
    assert arb.needs_macro_decision(s_one) == "escalate"
    assert d3.heads == (1, 0, 0, 0, 0, 0)

    # Resolving via CancelIntent('escalate') returns control to COMBAT
    arb.submit_intent(CancelIntent(id="escalate"), frame=32)
    d4 = arb.step(s_one, frame=36, combat_fn=lambda s, g: CombatAction(7, 4), macro_fn=lambda s, g, r: MacroAction())
    assert d4.mode == ArbiterMode.COMBAT
    assert d4.escalate_reason is None
    assert d4.heads == (7, 4, 0, 0, 0, 0)


def test_goal_timeout_triggers_escalate_and_goto_cell_completion():
    arb = Arbiter(ArbiterConfig())
    s = make_snapshot(room_id=(84,), room_clear=True, enemies=0, px=100.0, py=100.0)
    arb.reset(s, frame=0)
    arb.submit_intent(GoalIntent(kind=GoalKind.GOTO_CELL, target=(10, 4), timeout_frames=16, id="c1"), frame=0)

    d1 = arb.step(s, frame=8, combat_fn=lambda s, g: CombatAction(), macro_fn=lambda s, g, r: MacroAction(move=3))
    assert d1.mode == ArbiterMode.MACRO

    # Timeout at frame 16 -> ESCALATE
    d2 = arb.step(s, frame=16, combat_fn=lambda s, g: CombatAction(), macro_fn=lambda s, g, r: MacroAction())
    assert d2.mode == ArbiterMode.ESCALATE
    assert d2.escalate_reason == "goal_timeout"
    assert any(e.kind == "goal_timeout" for e in d2.events)

    # New GOTO_CELL resolves escalation and completes upon arrival
    arb.submit_intent(GoalIntent(kind=GoalKind.GOTO_CELL, target=(2, 2), timeout_frames=40, id="c2"), frame=16)
    d3 = arb.step(s, frame=20, combat_fn=lambda s, g: CombatAction(), macro_fn=lambda s, g, r: MacroAction())
    assert d3.mode == ArbiterMode.MACRO
    assert arb.active_goal is None
    assert any(e.kind == "goal_completed" for e in d3.events)


def test_takeover_preemption_expiry_and_mask_update():
    arb = Arbiter(ArbiterConfig(respect_mask_in_takeover=False))
    s_fight = make_snapshot(room_id=(85,), room_clear=False, enemies=1)
    arb.reset(s_fight, frame=0)

    # Hard takeover preempts COMBAT and bypasses utility head mask
    arb.submit_intent(TakeoverIntent(source="human", until="frame:12", id="tk1"), frame=0)
    d1 = arb.step(
        s_fight,
        frame=4,
        combat_fn=lambda s, g: CombatAction(1, 1),
        macro_fn=lambda s, g, r: MacroAction(),
        takeover_fn=lambda s, t: MacroAction(move=2, shoot=3, bomb=1),
    )
    assert d1.mode == ArbiterMode.TAKEOVER
    assert d1.heads == (2, 3, 1, 0, 0, 0)

    # At frame 12, takeover expires and COMBAT resumes with bomb masked to 0
    d2 = arb.step(
        s_fight,
        frame=12,
        combat_fn=lambda s, g: CombatAction(7, 4),
        macro_fn=lambda s, g, r: MacroAction(),
        takeover_fn=lambda s, t: MacroAction(move=2, shoot=3, bomb=1),
    )
    assert d2.mode == ArbiterMode.COMBAT
    assert d2.heads == (7, 4, 0, 0, 0, 0)
    assert any(e.kind == "takeover_ended" for e in d2.events)

    # MaskIntent enables bomb in MACRO mode
    s_clear = make_snapshot(room_id=(85,), room_clear=True, enemies=0)
    arb.submit_intent(MaskIntent(bomb=True, item=False, pill=False, drop=False), frame=16)
    d3 = arb.step(
        s_clear,
        frame=16,
        combat_fn=lambda s, g: CombatAction(),
        macro_fn=lambda s, g, r: MacroAction(move=0, shoot=0, bomb=1, item=1),
    )
    assert d3.mode == ArbiterMode.MACRO
    assert d3.heads == (0, 0, 1, 0, 0, 0)  # bomb allowed, item still masked
