"""Unit tests for arbiter.protocol: intent parsing, validation, and 720-action composition."""
import pytest

from isaac_bridge.schema_v3 import action_of_code

from arbiter.protocol import (
    ActionMask,
    CancelIntent,
    CombatAction,
    GoalIntent,
    GoalKind,
    MacroAction,
    MaskIntent,
    TakeoverIntent,
    compose_action,
    parse_intent,
)


def test_parse_and_roundtrip_all_intent_types():
    payloads = [
        {"type": "goal", "kind": "clear", "target": None, "timeout_frames": 180, "id": "g1"},
        {"type": "goal", "kind": "clear", "target": None, "timeout_frames": 180, "style": "speedrun", "id": "g1s"},
        {"type": "goal", "kind": "goto_cell", "target": [7, 4], "timeout_frames": 120, "id": "g2"},
        {"type": "goal", "kind": "goto_door", "target": [14, 4], "timeout_frames": 240},
        {"type": "goal", "kind": "hold", "target": None, "timeout_frames": 60},
        {"type": "mask", "bomb": False, "item": True, "pill": False, "drop": False, "id": "m1"},
        {"type": "takeover", "source": "human", "until": "release", "id": "t1"},
        {"type": "takeover", "source": "llm", "until": "frame:512"},
        {"type": "cancel", "id": "g1"},
    ]
    for raw in payloads:
        parsed = parse_intent(raw)
        again = parse_intent(parsed.to_dict())
        assert again == parsed


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "unknown"},
        {"type": "goal", "kind": "goto_cell", "target": None},
        {"type": "goal", "kind": "goto_door", "target": [28, 4]},
        {"type": "goal", "kind": "clear", "timeout_frames": 0},
        {"type": "mask", "bomb": "yes"},
        {"type": "takeover", "source": "rl", "until": "release"},
        {"type": "takeover", "source": "llm", "until": "frame:-5"},
        {"type": "takeover", "source": "human", "until": "never"},
        {"type": "cancel", "id": ""},
    ],
)
def test_parse_intent_rejects_invalid_payloads(bad):
    with pytest.raises((ValueError, KeyError)):
        parse_intent(bad)


def test_compose_action_enforces_mask_and_bijection():
    default_mask = ActionMask()  # all utility heads False
    code, heads = compose_action(3, 2, bomb=1, item=1, pill=1, drop=1, mask=default_mask, apply_mask=True)
    assert heads == (3, 2, 0, 0, 0, 0)
    assert action_of_code(code) == heads

    bomb_only = ActionMask(bomb=True, item=False, pill=False, drop=False)
    code2, heads2 = compose_action(5, 4, bomb=1, item=1, pill=1, drop=1, mask=bomb_only, apply_mask=True)
    assert heads2 == (5, 4, 1, 0, 0, 0)
    assert action_of_code(code2) == heads2

    # Unmasked hard takeover passes all 6 heads through
    code3, heads3 = compose_action(8, 1, bomb=1, item=1, pill=1, drop=1, mask=default_mask, apply_mask=False)
    assert heads3 == (8, 1, 1, 1, 1, 1)
    assert action_of_code(code3) == heads3


def test_action_bounds_validation():
    assert CombatAction(8, 4) == CombatAction(move=8, shoot=4)
    assert MacroAction(1, 2, 1, 0, 1, 0).as_tuple() == (1, 2, 1, 0, 1, 0)
    with pytest.raises(ValueError):
        CombatAction(move=9, shoot=0)
    with pytest.raises(ValueError):
        CombatAction(move=0, shoot=5)
    with pytest.raises(ValueError):
        MacroAction(bomb=2)
