"""Unit tests for visible-v3 decoding, BFS navigation, and scripted M1 stubs."""
import numpy as np

from isaac_bridge import schema_v3 as V3

from arbiter.obs import RoomType, decode_obs
from arbiter.protocol import GoalIntent, GoalKind
from arbiter.stubs import GridNavigator, HeuristicCombatPolicy, ScriptedMacroPolicy, bfs_path


def _pack(fields: dict[str, int], layout) -> float:
    word, shift = 0, 0
    for name, bits in layout:
        word |= (int(fields.get(name, 0)) & ((1 << bits) - 1)) << shift
        shift += bits
    return float(word)


def build_synthetic_v3_frame(
    *,
    px: float = 300.0,
    py: float = 180.0,
    clear: int = 1,
    doors: list[tuple[int, int, int, int, int, int]] | None = None,
    rocks: list[tuple[int, int]] | None = None,
    enemies: list[tuple[float, float]] | None = None,
) -> dict[str, np.ndarray]:
    gw, gh = 15, 9
    canvas = np.zeros((V3.CANVAS_H, V3.CANVAS_W, V3.ROOM_WORDS), dtype=np.float32)
    for r in range(gh):
        for c in range(gw):
            inside = 1 if (1 <= c <= gw - 2 and 1 <= r <= gh - 2) else 0
            solid = 0 if inside else 1
            coll = 0 if inside else 4
            canvas[r, c, 0] = _pack({"inside": inside, "collision": coll, "solid": solid}, V3.ROOM_W0)

    for c, r in rocks or []:
        canvas[r, c, 0] = _pack({"inside": 1, "collision": 3, "solid": 1}, V3.ROOM_W0)

    for c, r, is_open, locked, tgt, vis in doors or []:
        canvas[r, c, 0] = _pack(
            {
                "inside": 0,
                "collision": 5 if is_open else 4,
                "solid": 1,
                "door": 1,
                "door_open": is_open,
                "door_locked": locked,
                "door_target": tgt,
                "visited": vis,
                "clear": vis,
            },
            V3.ROOM_W0,
        )

    minimap = np.zeros((V3.MAP_SIDE * V3.MAP_SIDE,), dtype=np.float32)
    minimap[84] = _pack({"shown": 1, "visited": 1, "clear": clear, "current": 1, "icon": 1}, V3.MAP_BITS)

    P = np.zeros((1, V3.PF), dtype=np.float32)
    P[0, V3.col(V3.P_COLS, "x")] = px
    P[0, V3.col(V3.P_COLS, "y")] = py
    P[0, V3.col(V3.P_COLS, "hearts")] = 6.0
    P[0, V3.col(V3.P_COLS, "max_hearts")] = 6.0
    P[0, V3.col(V3.P_COLS, "grid_w")] = gw
    P[0, V3.col(V3.P_COLS, "grid_h")] = gh
    P[0, V3.col(V3.P_COLS, "controls")] = 1.0
    P[0, V3.col(V3.P_COLS, "stage")] = 1.0
    P[0, V3.col(V3.P_COLS, "room_type")] = 1.0

    E = np.zeros((len(enemies or []), V3.EF), dtype=np.float32)
    for i, (ex, ey) in enumerate(enemies or []):
        E[i, V3.col(V3.E_COLS, "type")] = 10
        E[i, V3.col(V3.E_COLS, "x")] = ex
        E[i, V3.col(V3.E_COLS, "y")] = ey
        E[i, V3.col(V3.E_COLS, "kind")] = V3.ENTITY_KIND["npc"]
        E[i, V3.col(V3.E_COLS, "npc_flags")] = 1 | 2 | 8

    return {"canvas": canvas, "minimap": minimap, "P": P, "E": E}


def test_decode_v3_and_door_preference_avoids_curse_room():
    frame = build_synthetic_v3_frame(
        doors=[
            (7, 0, 1, 0, int(RoomType.CURSE), 0),
            (14, 4, 1, 0, int(RoomType.DEFAULT), 0),
            (0, 4, 1, 0, int(RoomType.DEFAULT), 1),
        ]
    )
    snap = decode_obs(frame)
    assert not snap.dead
    assert snap.room_id == (84,)
    assert snap.room_clear is True
    assert not snap.in_combat
    assert len(snap.open_doors) == 3

    macro = ScriptedMacroPolicy()
    intents = macro.plan_intents(snap, active_goal=None, escalate_reason=None)
    assert len(intents) == 1
    assert isinstance(intents[0], GoalIntent)
    assert intents[0].kind == GoalKind.GOTO_DOOR
    # Must prefer unvisited DEFAULT (14, 4) over CURSE (7, 0) and visited DEFAULT (0, 4)
    assert intents[0].target == (14, 4)


def test_bfs_routes_around_rock_barrier_to_open_door():
    # Vertical rock wall at col=8 rows 1..6, leaving a gap at row=7
    rocks = [(8, r) for r in range(1, 7)]
    frame = build_synthetic_v3_frame(
        px=180.0,  # col 4
        py=180.0,  # row 4
        doors=[(14, 4, 1, 0, int(RoomType.DEFAULT), 0)],
        rocks=rocks,
    )
    snap = decode_obs(frame)
    path = bfs_path(snap, (snap.player.col, snap.player.row), (14, 4), allow_goal_wall=True)
    assert path is not None
    assert path[0] == (4, 4)
    assert path[-1] == (14, 4)
    # Every intermediate cell must avoid the rock wall
    for c, r in path[1:-1]:
        assert (c, r) not in rocks
        assert snap.walkable[r, c]
    assert (8, 7) in path

    nav = GridNavigator()
    move = nav.steer_to_cell(snap, (14, 4), is_door=True)
    assert move != 0


def test_heuristic_combat_aims_and_only_outputs_move_shoot():
    frame = build_synthetic_v3_frame(
        px=220.0,
        py=180.0,
        clear=0,
        enemies=[(420.0, 180.0)],  # directly to the right
    )
    snap = decode_obs(frame)
    assert snap.in_combat
    combat = HeuristicCombatPolicy()
    act = combat.act(snap, active_goal=None)
    assert act.shoot == 2  # SHOOTRIGHT
    assert 0 <= act.move < 9
