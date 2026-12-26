"""Convert live Lua Mod JSON observations into exact visible-v3 numpy dicts.

Matches AIsaac 0.2.0 `visible_producer.py` & `schema_v3.py` bit-for-bit so that
checkpoints trained on Linux AIsaac receive identical feature distributions when
running locally on macOS Afterbirth+.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence, Tuple

import numpy as np

from arbiter._schema_v3 import V3

_P_COL = {c[0]: i for i, c in enumerate(V3.P_COLS) if c[1] != "reserved"}
_E_COL = {c[0]: i for i, c in enumerate(V3.E_COLS) if c[1] != "reserved"}

_HEALTH_KEYS = ("hearts", "max_hearts", "soul", "bone", "eternal", "golden", "broken", "rotten")


def hash_anim_id(anm2_file: str, anim_name: str) -> int:
    """Deterministic FNV-1a 32-bit hash mapped to [1, 4095], or 0 if unknown."""
    if not anim_name:
        return 0
    key = f"{anm2_file}:{anim_name}".encode("utf-8", errors="ignore")
    h = 2166136261
    for b in key:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return (h % 4095) + 1


def _pack_bits(fields: Mapping[str, int], layout: Tuple[Tuple[str, int], ...]) -> float:
    word = 0
    shift = 0
    for name, bits in layout:
        mask = (1 << bits) - 1
        val = int(fields.get(name, 0))
        if val < 0:
            val = 0
        elif val > mask:
            val = mask
        word |= (val & mask) << shift
        shift += bits
    return float(word)


def _cell_of(x: float, y: float, gw: int, gh: int) -> Tuple[int, int] | None:
    col = math.floor(x / V3.CELL)
    row = math.floor(y / V3.CELL)
    if 0 <= col < gw and 0 <= row < gh:
        return (col, row)
    return None


def _entity_priority(e: Mapping[str, Any]) -> int:
    """Exact match to AIsaac `v3_priority` on raw Lua kind (0..9)."""
    k = int(e.get("kind", 0))
    t = int(e.get("type", 0))
    if k == 5 or t in (5, 6, 1022, 1023):
        return 0  # interactable / pickup
    if k == 6 or (int(e.get("npc_flags", 0)) & 1) != 0:
        return 1  # monster / NPC
    if t == 3:
        return 2  # familiar
    if k in (1, 2, 3, 4, 7) or t in (2, 4, 7, 8, 9) or (t == 1000 and float(e.get("cdmg", 0.0)) > 0.0):
        return 3  # projectile / tear / laser / bomb / knife / hazard effect
    return 4  # other


def _prioritize_entities(
    entities: Sequence[Mapping[str, Any]],
    px_world: float,
    py_world: float,
) -> list[Mapping[str, Any]]:
    keyed: list[tuple[int, float, int]] = []
    for idx, e in enumerate(entities):
        ex = float(e.get("x", 0.0))
        ey = float(e.get("y", 0.0))
        if not (math.isfinite(ex) and math.isfinite(ey)):
            continue
        dx = ex - px_world
        dy = ey - py_world
        keyed.append((_entity_priority(e), dx * dx + dy * dy, idx))
    keyed.sort()
    return [entities[i] for _, _, i in keyed[: V3.CAP_ENTITY]]


def build_v3_frame(
    raw: Mapping[str, Any],
    *,
    stall_share: float = 0.0,
) -> dict[str, np.ndarray]:
    """Build unpacked visible-v3 arrays (`canvas`, `minimap`, `P`, `E`) from Lua Mod JSON."""
    origin = raw.get("origin") or (40.0, 120.0)
    ox = float(origin[0])
    oy = float(origin[1])
    gw = max(1, min(V3.CANVAS_W, int(raw.get("gw", 15))))
    gh = max(1, min(V3.CANVAS_H, int(raw.get("gh", 9))))
    curses = int(raw.get("curses", 0))
    unknown_health = bool(curses & 8)

    # 1) Full-room 16x28x5 canvas
    canvas = np.zeros((V3.CANVAS_H, V3.CANVAS_W, V3.ROOM_WORDS), dtype=np.float32)
    raw_cells = raw.get("cells") or ()
    n_cells = min(len(raw_cells), gw * gh)
    w0_cells: list[dict[str, int]] = [{} for _ in range(gw * gh)]
    w1_cells: list[dict[str, int]] = [{} for _ in range(gw * gh)]
    raw_words: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * (gw * gh)

    for i in range(n_cells):
        c = raw_cells[i]
        inside = int(c[0]) if len(c) > 0 else 0
        coll = int(c[1]) if len(c) > 1 else 0
        solid = int(c[2]) if len(c) > 2 else 0
        pit = int(c[3]) if len(c) > 3 else 0
        destr = int(c[4]) if len(c) > 4 else 0
        hazard = int(c[5]) if len(c) > 5 else 0
        gt = int(c[6]) if len(c) > 6 else 0
        gv = int(c[7]) if len(c) > 7 else 0
        gs = int(c[8]) if len(c) > 8 else 0
        w0_cells[i] = {
            "inside": inside,
            "collision": coll,
            "solid": solid,
            "pit": pit,
            "destructible": destr,
            "hazard": hazard,
            "exit": 1 if gt in (17, 18) else 0,
        }
        raw_words[i] = (float(gt), float(gv), float(gs))

    for d in raw.get("doors") or ():
        at = _cell_of(float(d.get("x", 0.0)) - ox, float(d.get("y", 0.0)) - oy, gw, gh)
        if at is None:
            continue
        idx = at[1] * gw + at[0]
        w0_cells[idx].update(
            door=1,
            door_open=int(d.get("open", 0)),
            door_locked=int(d.get("locked", 0)),
            door_target=int(d.get("target", 0)),
            visited=int(d.get("visited", 0)),
            clear=int(d.get("clear", 0)),
        )
        w1_cells[idx].update(
            door_variant=int(d.get("variant", 0)),
            door_state=int(d.get("state", 0)),
        )

    for i in range(gw * gh):
        r, c_idx = divmod(i, gw)
        gt_f, gv_f, gs_f = raw_words[i]
        canvas[r, c_idx, 0] = _pack_bits(w0_cells[i], V3.ROOM_W0)
        canvas[r, c_idx, 1] = _pack_bits(w1_cells[i], V3.ROOM_W1)
        canvas[r, c_idx, 2] = gt_f
        canvas[r, c_idx, 3] = gv_f
        canvas[r, c_idx, 4] = gs_f

    # 2) 13x13 minimap
    minimap = np.zeros((V3.MAP_SIDE * V3.MAP_SIDE,), dtype=np.float32)
    for entry in raw.get("map") or ():
        if len(entry) < 6:
            continue
        gi, shape, icon, visited, clear, current = (int(entry[k]) for k in range(6))
        for delta in V3.MAP_SHAPE_CELLS.get(shape, (0,)):
            j = gi + delta
            if 0 <= j < V3.MAP_SIDE * V3.MAP_SIDE:
                minimap[j] = _pack_bits(
                    {
                        "shown": 1,
                        "visited": visited,
                        "clear": clear,
                        "current": current,
                        "icon": icon,
                    },
                    V3.MAP_BITS,
                )

    # 3) Player P (1, 192)
    p_raw = raw.get("player")
    if p_raw is None:
        bodies = raw.get("bodies") or ()
        p_raw = bodies[0] if bodies else None

    if not p_raw:
        return {
            "canvas": canvas,
            "minimap": minimap,
            "P": np.zeros((0, V3.PF), dtype=np.float32),
            "E": np.zeros((0, V3.EF), dtype=np.float32),
        }

    P = np.zeros((1, V3.PF), dtype=np.float32)
    p0 = P[0]
    px_world = float(p_raw.get("x", ox + 240.0))
    py_world = float(p_raw.get("y", oy + 160.0))
    p0[_P_COL["x"]] = px_world - ox
    p0[_P_COL["y"]] = py_world - oy
    p0[_P_COL["vx"]] = float(p_raw.get("vx", 0.0))
    p0[_P_COL["vy"]] = float(p_raw.get("vy", 0.0))
    p0[_P_COL["size"]] = float(p_raw.get("size", 10.0))

    if not unknown_health:
        for hk in _HEALTH_KEYS:
            if hk in _P_COL:
                p0[_P_COL[hk]] = float(p_raw.get(hk, 0.0))
    p0[_P_COL["health_known"]] = 0.0 if unknown_health else 1.0

    for key in (
        "extra_lives",
        "coins",
        "bombs",
        "keys",
        "damage",
        "max_fire_delay",
        "shot_speed",
        "range",
        "move_speed",
        "luck",
        "can_fly",
        "invulnerable",
        "controls",
        "dead",
        "sprite_frame",
    ):
        if key in _P_COL:
            p0[_P_COL[key]] = float(p_raw.get(key, 0.0))

    p0[_P_COL["stall_share"]] = float(np.clip(stall_share, 0.0, 1.0))
    p0[_P_COL["grid_w"]] = float(gw)
    p0[_P_COL["grid_h"]] = float(gh)
    p0[_P_COL["stage"]] = float(raw.get("stage", 1))
    p0[_P_COL["room_type"]] = float(raw.get("room_type", 1))
    p0[_P_COL["body_role"]] = 1.0
    p0[_P_COL["position_known"]] = 1.0
    p0[_P_COL["game_version"]] = float(raw.get("game_version", 1))

    # 4) Entities E (N, 64)
    raw_ents = _prioritize_entities(raw.get("entities") or (), px_world, py_world)
    E = np.zeros((len(raw_ents), V3.EF), dtype=np.float32)
    for i, ent in enumerate(raw_ents):
        row = E[i]
        row[_E_COL["type"]] = float(ent.get("type", 0))
        row[_E_COL["variant"]] = float(ent.get("variant", 0))
        row[_E_COL["subtype"]] = float(ent.get("subtype", 0))
        row[_E_COL["x"]] = float(ent.get("x", 0.0)) - ox
        row[_E_COL["y"]] = float(ent.get("y", 0.0)) - oy
        row[_E_COL["vx"]] = float(ent.get("vx", 0.0))
        row[_E_COL["vy"]] = float(ent.get("vy", 0.0))
        row[_E_COL["size"]] = float(ent.get("size", 0.0))
        row[_E_COL["cdmg"]] = float(ent.get("cdmg", 0.0))
        row[_E_COL["sprite_frame"]] = float(ent.get("sprite_frame", 0.0))
        row[_E_COL["age"]] = float(ent.get("age", 0.0))
        # Raw Lua kind (0..9) -> wire visible-v3 kind (1..10, matching V3.ENTITY_KIND)
        row[_E_COL["kind"]] = float(int(ent.get("kind", 0)) + 1)
        row[_E_COL["npc_flags"]] = float(ent.get("npc_flags", 0))
        row[_E_COL["flip_x"]] = float(ent.get("flip_x", 0))
        row[_E_COL["champion"]] = float(ent.get("champion", 0))
        row[_E_COL["boss_hp"]] = float(ent.get("boss_hp", 0.0))
        row[_E_COL["height"]] = float(ent.get("height", 0.0))
        row[_E_COL["fall"]] = float(ent.get("fall", 0.0))
        row[_E_COL["scale"]] = float(ent.get("scale", 0.0))
        row[_E_COL["price"]] = float(ent.get("price", 0.0))
        row[_E_COL["identity_known"]] = float(ent.get("identity_known", 1))

        if "anim_id" in ent and int(ent["anim_id"]) > 0:
            row[_E_COL["anim_id"]] = float(int(ent["anim_id"]))
        else:
            aname = str(ent.get("anim_name", "") or "")
            afile = str(ent.get("anm2", "") or "")
            if aname:
                row[_E_COL["anim_id"]] = float(hash_anim_id(afile, aname))

    return {
        "canvas": canvas,
        "minimap": minimap,
        "P": P,
        "E": E,
    }
