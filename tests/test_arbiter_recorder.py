"""Unit tests for arbiter.recorder JSONL event log round-trip and transition queries."""
from pathlib import Path

from arbiter.protocol import ArbiterMode, CombatAction, GoalIntent, GoalKind, MacroAction
from arbiter.recorder import EventLog
from arbiter.state_machine import Arbiter, ArbiterConfig
from test_arbiter_state_machine import make_snapshot


def test_event_log_jsonl_roundtrip_and_transitions(tmp_path: Path):
    arb = Arbiter(ArbiterConfig())
    log = EventLog()

    s1 = make_snapshot(room_id=(84,), room_clear=True, enemies=0)
    arb.reset(s1, frame=0)
    arb.submit_intent(GoalIntent(kind=GoalKind.GOTO_DOOR, target=(14, 4), id="d1"), frame=0)
    dec1 = arb.step(s1, frame=0, combat_fn=lambda s, g: CombatAction(), macro_fn=lambda s, g, r: MacroAction(move=3))
    log.append(dec1, s1)

    s2 = make_snapshot(room_id=(85,), room_clear=False, enemies=1)
    dec2 = arb.step(s2, frame=4, combat_fn=lambda s, g: CombatAction(7, 2), macro_fn=lambda s, g, r: MacroAction())
    log.append(dec2, s2)

    s3 = make_snapshot(room_id=(85,), room_clear=True, enemies=0)
    dec3 = arb.step(s3, frame=8, combat_fn=lambda s, g: CombatAction(), macro_fn=lambda s, g, r: MacroAction(move=5))
    log.append(dec3, s3)

    path = log.save_jsonl(tmp_path / "events.jsonl")
    loaded = EventLog.load_jsonl(path)

    assert loaded.records == log.records
    assert loaded.action_sequence() == [dec1.action_code, dec2.action_code, dec3.action_code]
    assert loaded.mode_transitions() == [
        (1, ArbiterMode.MACRO.value, ArbiterMode.COMBAT.value),
        (2, ArbiterMode.COMBAT.value, ArbiterMode.MACRO.value),
    ]
