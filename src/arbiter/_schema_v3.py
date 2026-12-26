"""Pure-Python visible-v3 schema compatibility layer.

When `isaac_bridge` (AIsaac SDK 0.2.0, Linux x86-64) is installed, this module
re-exports `isaac_bridge.schema_v3` directly so training/eval on Linux uses the
upstream module verbatim.

When running locally on macOS/Windows without `isaac_bridge`, this module
provides the exact bit-compatible visible-v3 constants and helpers so `arbiter`,
`combat.policy`, `combat.obs_encoder`, and `local_play` run standalone with only
PyTorch and NumPy.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Tuple

try:
    from isaac_bridge import schema_v3 as V3  # type: ignore[import-not-found]
    USING_UPSTREAM_SCHEMA = True
except ImportError:
    USING_UPSTREAM_SCHEMA = False

    def _cols(spec: list[tuple[int, str, str, str, float]], width: int) -> Tuple[Tuple[str, str, str, float], ...]:
        cols: list[Tuple[str, str, str, float]] = [("reserved", "reserved", "", 0.0)] * width
        for c, name, kind, unit, scale in spec:
            assert cols[c][0] == "reserved", c
            cols[c] = (name, kind, unit, float(scale))
        return tuple(cols)

    def _block(start: int, n: int, prefix: str, kind: str, unit: str = "", scale: float = 1.0) -> list[tuple[int, str, str, str, float]]:
        return [(start + i, f"{prefix}{i}", kind, unit, scale) for i in range(n)]

    _CANVAS_H, _CANVAS_W = 16, 28
    _CELL = 40
    _ROOM_WORDS = 5
    _ROOM_W0 = (
        ("inside", 1),
        ("collision", 3),
        ("solid", 1),
        ("pit", 1),
        ("destructible", 1),
        ("hazard", 1),
        ("door", 1),
        ("door_open", 1),
        ("door_locked", 1),
        ("door_target", 6),
        ("visited", 1),
        ("clear", 1),
        ("exit", 1),
    )
    _ROOM_W1 = (
        ("door_variant", 6),
        ("door_state", 4),
        ("red_room", 1),
        ("reserved_a", 6),
        ("reserved_b", 6),
    )
    _ROOM_RAW = ("grid_type", "grid_variant", "grid_state")
    _LOCAL_SIDE = 9
    _LOCAL = _LOCAL_SIDE * _LOCAL_SIDE * _ROOM_WORDS
    _MAP_SIDE = 13
    _MAP_BITS = (
        ("shown", 1),
        ("visited", 1),
        ("clear", 1),
        ("current", 1),
        ("icon", 6),
        ("reserved", 6),
    )
    _MAP_ICONS = 64
    _MAP_SHAPE_CELLS = {
        1: (0,),
        2: (0,),
        3: (0,),
        4: (0, 13),
        5: (0, 13),
        6: (0, 1),
        7: (0, 1),
        8: (0, 1, 13, 14),
        9: (1, 13, 14),
        10: (0, 13, 14),
        11: (0, 1, 14),
        12: (0, 1, 13),
    }

    _PF, _EF, _NF, _SF = 192, 64, 8, 24
    _CAP_ENTITY = 128
    _CAP_BODY = 8
    _ENTITY_CLASSES = ("interactable", "monster", "familiar", "projectile", "other")

    _P_SPEC = [
        (0, "x", "num", "canvas-frame px", 520),
        (1, "y", "num", "canvas-frame px", 520),
        (2, "vx", "num", "px/frame", 10),
        (3, "vy", "num", "px/frame", 10),
        (4, "size", "num", "px", 20),
        (5, "hearts", "num", "red half hearts", 12),
        (6, "max_hearts", "num", "half hearts", 12),
        (7, "soul", "num", "soul half hearts", 12),
        (8, "bone", "num", "bone hearts", 6),
        (9, "eternal", "num", "eternal hearts", 2),
        (10, "golden", "num", "golden hearts", 2),
        (11, "broken", "num", "broken hearts", 12),
        (12, "rotten", "num", "rotten hearts", 12),
        (13, "extra_lives", "num", "lives", 4),
        (14, "coins", "num", "coins", 100),
        (15, "bombs", "num", "bombs", 100),
        (16, "keys", "num", "keys", 100),
        (17, "giga_bombs", "num", "giga bombs", 10),
        (18, "golden_bomb", "num", "0/1", 1),
        (19, "golden_key", "num", "0/1", 1),
        (20, "poop_mana", "num", "poop mana", 9),
        (21, "soul_charge", "num", "soul charge", 99),
        (22, "blood_charge", "num", "blood charge", 99),
        (23, "damage", "num", "Damage", 10),
        (24, "max_fire_delay", "num", "MaxFireDelay frames", 20),
        (25, "shot_speed", "num", "ShotSpeed", 2),
        (26, "range", "num", "tear range px", 500),
        (27, "move_speed", "num", "MoveSpeed", 2),
        (28, "luck", "num", "Luck", 5),
        (29, "can_fly", "num", "0/1", 1),
        (30, "invulnerable", "num", "0/1", 1),
        (31, "controls", "num", "0/1 ControlsEnabled", 1),
        (32, "dead", "num", "0/1", 1),
        (33, "head_dir", "cat:direction", "Direction", 1),
        (34, "fire_dir", "cat:direction", "Direction", 1),
        (35, "move_dir", "cat:direction", "Direction", 1),
        (36, "sprite_frame", "num", "sprite frame", 60),
        (37, "weapon_charge", "num", "charge counter frames", 60),
        (38, "body_index", "num", "index in the frame", 4),
        (39, "linked_body", "num", "partner index + 1", 4),
        (40, "stall_share", "num", "stall share 0..1", 1),
        (41, "grid_w", "num", "GetGridWidth", 28),
        (42, "grid_h", "num", "GetGridHeight", 16),
        (48, "health_known", "known", "not Curse of the Unknown", 1),
        (49, "controller_known", "known", "ControllerIndex present", 1),
        (50, "animation_known", "known", "animation name known", 1),
        (51, "weapon_charge_known", "known", "P 37 read", 1),
        (52, "bone_slots_known", "known", "IsBoneHeart readable", 1),
        (53, "stall_known", "known", "stall rule exists", 1),
        (54, "position_known", "known", "body is a room entity", 1),
        (56, "ptype", "cat:ptype", "PlayerType + 2", 1),
        (57, "body_role", "cat:body_role", "1 main", 1),
        (58, "controller", "cat:controller", "ControllerIndex + 2", 1),
        (59, "animation", "cat:animation", "animation idx", 1),
        (60, "stage", "cat:stage", "LevelStage", 1),
        (61, "stage_type", "cat:stage_type", "StageType + 1", 1),
        (62, "room_type", "cat:room_type", "RoomType", 1),
        (63, "difficulty", "cat:difficulty", "Difficulty + 1", 1),
        (64, "game_version", "cat:game_version", "1 AB+, 2 Rep, 3 Rep+", 1),
        (65, "control_scheme", "cat:control_scheme", "control scheme", 1),
    ] + _block(72, 32, "curse", "bit") + _block(104, 24, "black_slot", "bit") + _block(
        128, 24, "bone_slot", "bit"
    ) + _block(152, 24, "weapon", "bit") + [
        (176 + i, f"overflow_{c}", "num", "overflow", 128) for i, c in enumerate(_ENTITY_CLASSES)
    ]
    _P_COLS = _cols(_P_SPEC, _PF)

    _E_SPEC = [
        (0, "type", "id", "EntityType", 1),
        (1, "variant", "id", "variant", 1),
        (2, "subtype", "id", "subtype", 1),
        (3, "x", "num", "canvas-frame px", 520),
        (4, "y", "num", "canvas-frame px", 520),
        (5, "vx", "num", "px/frame", 10),
        (6, "vy", "num", "px/frame", 10),
        (7, "size", "num", "px", 20),
        (8, "size_mx", "num", "SizeMulti x", 1),
        (9, "size_my", "num", "SizeMulti y", 1),
        (10, "coll", "num", "EntityCollisionClass", 4),
        (11, "gcoll", "num", "GridCollisionClass", 8),
        (12, "cdmg", "num", "CollisionDamage", 2),
        (13, "sprite_frame", "num", "frame", 60),
        (14, "age", "num", "FrameCount", 60),
        (15, "kind", "cat:entity_kind", "raw kind + 1", 1),
        (16, "npc_flags", "bits8", "1 IsEnemy, 2 IsVulnerableEnemy, 4 IsBoss, 8 CanShutDoors", 1),
        (17, "anim", "num", "short animation list index", 8),
        (18, "flip_x", "num", "0/1", 1),
        (19, "champion", "cat:champion", "ChampionColorIdx + 2", 1),
        (20, "boss_hp", "num", "visible boss bar fraction", 1),
        (21, "height", "num", "Height", 30),
        (22, "fall", "num", "FallingSpeed", 10),
        (23, "scale", "num", "Scale", 1),
        (24, "l_cos", "num", "laser cos", 1),
        (25, "l_sin", "num", "laser sin", 1),
        (26, "l_len", "num", "laser length px", 300),
        (27, "l_ex", "num", "laser end x", 520),
        (28, "l_ey", "num", "laser end y", 520),
        (29, "l_radius", "num", "laser radius", 100),
        (30, "l_circle", "num", "0/1", 1),
        (31, "price", "cat:price", "Price", 1),
        (32, "identity_known", "known", "type/variant/subtype readable", 1),
        (33, "flags_known", "bits8", "flags known", 1),
    ] + _block(34, 8, "tear_w", "word16") + _block(42, 4, "proj_w", "word16") + _block(
        46, 4, "eflag_w", "word16"
    ) + [(50, "anim_id", "anim", "hash(anm2 file, animation) mod 4095 + 1", 1)]
    _E_COLS = _cols(_E_SPEC, _EF)

    _ENTITY_KIND = {
        "other": 1,
        "tear": 2,
        "projectile": 3,
        "laser": 4,
        "bomb": 5,
        "pickup": 6,
        "npc": 7,
        "knife": 8,
        "familiar": 9,
        "effect": 10,
    }

    _HEADS = ("move", "shoot", "bomb", "item", "pill", "drop")
    _HEAD_SIZES = (9, 5, 2, 2, 2, 2)
    _MOVE = (
        (),
        ("UP",),
        ("UP", "RIGHT"),
        ("RIGHT",),
        ("RIGHT", "DOWN"),
        ("DOWN",),
        ("DOWN", "LEFT"),
        ("LEFT",),
        ("LEFT", "UP"),
    )
    _SHOOT = ((), ("SHOOTUP",), ("SHOOTRIGHT",), ("SHOOTDOWN",), ("SHOOTLEFT",))
    _BUTTON = {"bomb": "BOMB", "item": "ITEM", "pill": "PILLCARD", "drop": "DROP"}
    _BUTTON_ACTION_ABP = {
        "LEFT": 0,
        "RIGHT": 1,
        "UP": 2,
        "DOWN": 3,
        "SHOOTLEFT": 4,
        "SHOOTRIGHT": 5,
        "SHOOTUP": 6,
        "SHOOTDOWN": 7,
        "BOMB": 8,
        "ITEM": 9,
        "PILLCARD": 10,
        "DROP": 11,
    }

    def _col(cols: Tuple[Tuple[str, str, str, float], ...], name: str) -> int:
        for i, c in enumerate(cols):
            if c[0] == name:
                return i
        raise KeyError(name)

    def _action_code(m: int, s: int, b: int, i: int, p: int, d: int = 0) -> int:
        return m * 1 + s * 9 + b * 45 + i * 90 + p * 180 + d * 360

    def _action_of_code(code: int) -> Tuple[int, ...]:
        out: list[int] = []
        for size in _HEAD_SIZES:
            out.append(code % size)
            code //= size
        return tuple(out)

    V3 = SimpleNamespace(
        SCHEMA="isaac-visible-prlmens-g-v3",
        VERSION=2026111803,
        FRAME_BYTES=131072,
        MAGIC=61107,
        VERSION_BASE=2026000000,
        VERSION_WORD=111803,
        HEADER=8,
        CANVAS_H=_CANVAS_H,
        CANVAS_W=_CANVAS_W,
        CELL=_CELL,
        ROOM_WORDS=_ROOM_WORDS,
        ROOM_W0=_ROOM_W0,
        ROOM_W1=_ROOM_W1,
        ROOM_RAW=_ROOM_RAW,
        LOCAL_SIDE=_LOCAL_SIDE,
        LOCAL=_LOCAL,
        MAP_SIDE=_MAP_SIDE,
        MAP_BITS=_MAP_BITS,
        MAP_ICONS=_MAP_ICONS,
        MAP_SHAPE_CELLS=_MAP_SHAPE_CELLS,
        PF=_PF,
        EF=_EF,
        NF=_NF,
        SF=_SF,
        CAP_ENTITY=_CAP_ENTITY,
        CAP_BODY=_CAP_BODY,
        ENTITY_CLASSES=_ENTITY_CLASSES,
        P_COLS=_P_COLS,
        E_COLS=_E_COLS,
        ENTITY_KIND=_ENTITY_KIND,
        HEADS=_HEADS,
        HEAD_SIZES=_HEAD_SIZES,
        N_HEADS=len(_HEADS),
        N_ACTION_CODES=720,
        MOVE=_MOVE,
        SHOOT=_SHOOT,
        BUTTON=_BUTTON,
        BUTTON_ACTION_ABP=_BUTTON_ACTION_ABP,
        col=_col,
        action_code=_action_code,
        action_of_code=_action_of_code,
    )


CANVAS_H: int = V3.CANVAS_H
CANVAS_W: int = V3.CANVAS_W
HEAD_SIZES: Tuple[int, ...] = V3.HEAD_SIZES


def action_code(m: int, s: int, b: int, i: int, p: int, d: int = 0) -> int:
    return int(V3.action_code(m, s, b, i, p, d))


def action_of_code(code: int) -> Tuple[int, ...]:
    return tuple(int(x) for x in V3.action_of_code(code))


def col(cols: Any, name: str) -> int:
    return int(V3.col(cols, name))
