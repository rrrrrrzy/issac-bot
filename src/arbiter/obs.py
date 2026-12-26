"""Pure public visible-v3 observation decoder for the Arbiter and Macro layers.

Strictly uses public visible-v3 wire fields (never touches env.unwrapped.game or
privileged engine internals).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any, Mapping, Tuple

import numpy as np

from ._schema_v3 import V3

try:
    from isaac_bridge.isaac_gym import decode as _decode_gym_obs  # type: ignore[import-not-found]
except ImportError:
    _decode_gym_obs = None


class RoomType(IntEnum):
    """AB+ RoomType enum values observed in door_target / minimap icon / P.room_type."""

    NULL = 0
    DEFAULT = 1
    SHOP = 2
    ERROR = 3
    TREASURE = 4
    BOSS = 5
    MINIBOSS = 6
    SECRET = 7
    SUPERSECRET = 8
    ARCADE = 9
    CURSE = 10
    CHALLENGE = 11
    LIBRARY = 12
    SACRIFICE = 13
    DEVIL = 14
    ANGEL = 15
    DUNGEON = 16
    BOSSRUSH = 17
    ISAACS = 18
    BARREN = 19
    CHEST = 20
    DICE = 21
    BLACK_MARKET = 22
    GREED_EXIT = 23


# Precomputed column indices into P and E arrays.
_P_X = V3.col(V3.P_COLS, "x")
_P_Y = V3.col(V3.P_COLS, "y")
_P_VX = V3.col(V3.P_COLS, "vx")
_P_VY = V3.col(V3.P_COLS, "vy")
_P_HEARTS = V3.col(V3.P_COLS, "hearts")
_P_MAX_HEARTS = V3.col(V3.P_COLS, "max_hearts")
_P_SOUL = V3.col(V3.P_COLS, "soul")
_P_COINS = V3.col(V3.P_COLS, "coins")
_P_BOMBS = V3.col(V3.P_COLS, "bombs")
_P_KEYS = V3.col(V3.P_COLS, "keys")
_P_CAN_FLY = V3.col(V3.P_COLS, "can_fly")
_P_INVULN = V3.col(V3.P_COLS, "invulnerable")
_P_CONTROLS = V3.col(V3.P_COLS, "controls")
_P_DEAD = V3.col(V3.P_COLS, "dead")
_P_GRID_W = V3.col(V3.P_COLS, "grid_w")
_P_GRID_H = V3.col(V3.P_COLS, "grid_h")
_P_STAGE = V3.col(V3.P_COLS, "stage")
_P_ROOM_TYPE = V3.col(V3.P_COLS, "room_type")

_E_TYPE = V3.col(V3.E_COLS, "type")
_E_VARIANT = V3.col(V3.E_COLS, "variant")
_E_SUBTYPE = V3.col(V3.E_COLS, "subtype")
_E_X = V3.col(V3.E_COLS, "x")
_E_Y = V3.col(V3.E_COLS, "y")
_E_VX = V3.col(V3.E_COLS, "vx")
_E_VY = V3.col(V3.E_COLS, "vy")
_E_SIZE = V3.col(V3.E_COLS, "size")
_E_CDMG = V3.col(V3.E_COLS, "cdmg")
_E_KIND = V3.col(V3.E_COLS, "kind")
_E_NPC_FLAGS = V3.col(V3.E_COLS, "npc_flags")
_E_BOSS_HP = V3.col(V3.E_COLS, "boss_hp")


def unpack_bits(value: float | int, layout: Tuple[Tuple[str, int], ...]) -> dict[str, int]:
    """Unpack an LSB-first bitfield packed as float32/int."""
    word = int(round(float(value)))
    out: dict[str, int] = {}
    shift = 0
    for name, bits in layout:
        out[name] = (word >> shift) & ((1 << bits) - 1)
        shift += bits
    return out


def cell_center(col: int, row: int) -> Tuple[float, float]:
    """Canvas-frame pixel center of grid cell (col, row)."""
    return ((col + 0.5) * V3.CELL, (row + 0.5) * V3.CELL)


def cell_of_pos(x: float, y: float, grid_w: int, grid_h: int) -> Tuple[int, int]:
    """Clamp canvas-frame pixel position to valid cell coordinates (col, row)."""
    col = max(0, min(grid_w - 1, int(math.floor(x / V3.CELL))))
    row = max(0, min(grid_h - 1, int(math.floor(y / V3.CELL))))
    return (col, row)


@dataclass(frozen=True)
class PlayerState:
    x: float
    y: float
    vx: float
    vy: float
    col: int
    row: int
    hearts: float
    max_hearts: float
    soul: float
    coins: int
    bombs: int
    keys: int
    can_fly: bool
    invulnerable: bool
    controls_enabled: bool
    dead: bool
    stage: int
    room_type: int
    grid_w: int
    grid_h: int


@dataclass(frozen=True)
class DoorInfo:
    col: int
    row: int
    x: float
    y: float
    open: bool
    locked: bool
    target_type: int
    visited: bool
    clear: bool
    variant: int
    state: int
    direction: str  # "up" | "down" | "left" | "right" | "unknown"


@dataclass(frozen=True)
class EntityInfo:
    entity_type: int
    variant: int
    subtype: int
    x: float
    y: float
    vx: float
    vy: float
    size: float
    collision_damage: float
    kind: int
    npc_flags: int
    boss_hp: float

    @property
    def is_enemy(self) -> bool:
        return bool(self.npc_flags & 1)

    @property
    def is_vulnerable(self) -> bool:
        return bool(self.npc_flags & 2)

    @property
    def is_boss(self) -> bool:
        return bool(self.npc_flags & 4)

    @property
    def can_shut_doors(self) -> bool:
        return bool(self.npc_flags & 8)


@dataclass(frozen=True)
class MinimapCell:
    idx: int
    row: int
    col: int
    visited: bool
    clear: bool
    current: bool
    icon: int


@dataclass(frozen=True)
class RoomSnapshot:
    """Structured public view of one visible-v3 frame."""

    dead: bool
    player: PlayerState | None
    room_id: Tuple[int, ...]
    room_clear: bool
    grid_w: int
    grid_h: int
    walkable: np.ndarray  # shape (grid_h, grid_w), dtype=bool
    doors: Tuple[DoorInfo, ...]
    enemies: Tuple[EntityInfo, ...]
    projectiles: Tuple[EntityInfo, ...]
    pickups: Tuple[EntityInfo, ...]
    minimap: Tuple[MinimapCell, ...]

    @property
    def active_enemies(self) -> Tuple[EntityInfo, ...]:
        """Hostile enemies present in the room (vulnerable, door-shutting, or hostile NPCs)."""
        return self.enemies

    @property
    def vulnerable_enemies(self) -> Tuple[EntityInfo, ...]:
        return tuple(e for e in self.enemies if e.is_vulnerable)

    @property
    def in_combat(self) -> bool:
        """True when the room has active combat threats or has not cleared yet."""
        if self.dead:
            return False
        return (not self.room_clear) or bool(self.enemies)

    @property
    def open_doors(self) -> Tuple[DoorInfo, ...]:
        return tuple(d for d in self.doors if d.open and not d.locked)

    @property
    def boss_hp_sum(self) -> float:
        return float(sum(e.boss_hp for e in self.enemies if e.is_boss and e.boss_hp > 0))


def _infer_door_direction(col: int, row: int, inside_grid: np.ndarray, grid_w: int, grid_h: int) -> str:
    """Determine which direction walking from inside the room enters the door."""
    # Check adjacent interior cell: if interior is below door -> door is "up", etc.
    if row + 1 < grid_h and inside_grid[row + 1, col]:
        return "up"
    if row - 1 >= 0 and inside_grid[row - 1, col]:
        return "down"
    if col + 1 < grid_w and inside_grid[row, col + 1]:
        return "left"
    if col - 1 >= 0 and inside_grid[row, col - 1]:
        return "right"
    if row == 0:
        return "up"
    if row == grid_h - 1:
        return "down"
    if col == 0:
        return "left"
    if col == grid_w - 1:
        return "right"
    return "unknown"


def dead_snapshot() -> RoomSnapshot:
    return RoomSnapshot(
        dead=True,
        player=None,
        room_id=(),
        room_clear=False,
        grid_w=0,
        grid_h=0,
        walkable=np.zeros((0, 0), dtype=bool),
        doors=(),
        enemies=(),
        projectiles=(),
        pickups=(),
        minimap=(),
    )


def decode_v3_dict(frame_dict: Mapping[str, np.ndarray]) -> RoomSnapshot:
    """Parse an unpacked visible-v3 frame dict into a RoomSnapshot."""
    P = frame_dict["P"]
    if len(P) == 0:
        return dead_snapshot()
    p0 = P[0]
    dead = bool(int(round(float(p0[_P_DEAD]))))
    grid_w = max(1, min(V3.CANVAS_W, int(round(float(p0[_P_GRID_W])))))
    grid_h = max(1, min(V3.CANVAS_H, int(round(float(p0[_P_GRID_H])))))
    px, py = float(p0[_P_X]), float(p0[_P_Y])
    pcol, prow = cell_of_pos(px, py, grid_w, grid_h)
    can_fly = bool(int(round(float(p0[_P_CAN_FLY]))))

    player = PlayerState(
        x=px,
        y=py,
        vx=float(p0[_P_VX]),
        vy=float(p0[_P_VY]),
        col=pcol,
        row=prow,
        hearts=float(p0[_P_HEARTS]),
        max_hearts=float(p0[_P_MAX_HEARTS]),
        soul=float(p0[_P_SOUL]),
        coins=int(round(float(p0[_P_COINS]))),
        bombs=int(round(float(p0[_P_BOMBS]))),
        keys=int(round(float(p0[_P_KEYS]))),
        can_fly=can_fly,
        invulnerable=bool(int(round(float(p0[_P_INVULN])))),
        controls_enabled=bool(int(round(float(p0[_P_CONTROLS])))),
        dead=dead,
        stage=int(round(float(p0[_P_STAGE]))),
        room_type=int(round(float(p0[_P_ROOM_TYPE]))),
        grid_w=grid_w,
        grid_h=grid_h,
    )

    # Decode minimap (vectorized filter for shown cells)
    mm_raw = np.rint(frame_dict["minimap"]).astype(np.int32)
    shown_indices = np.flatnonzero(mm_raw & 1)
    mm_cells: list[MinimapCell] = []
    cur_indices: list[int] = []
    cur_clear_flags: list[bool] = []
    for idx_np in shown_indices:
        idx = int(idx_np)
        word = int(mm_raw[idx])
        row, col = divmod(idx, V3.MAP_SIDE)
        cell = MinimapCell(
            idx=idx,
            row=row,
            col=col,
            visited=bool((word >> 1) & 1),
            clear=bool((word >> 2) & 1),
            current=bool((word >> 3) & 1),
            icon=(word >> 4) & 63,
        )
        mm_cells.append(cell)
        if cell.current:
            cur_indices.append(idx)
            cur_clear_flags.append(cell.clear)

    # Decode room canvas (vectorized walkability + door extraction)
    canvas = frame_dict["canvas"]
    w0_grid = np.rint(canvas[:grid_h, :grid_w, 0]).astype(np.int32)
    inside_grid = (w0_grid & 1) != 0
    coll_grid = (w0_grid >> 1) & 7
    solid_grid = ((w0_grid >> 4) & 1) != 0
    pit_grid = ((w0_grid >> 5) & 1) != 0
    if can_fly:
        walkable = inside_grid & (~solid_grid) & ((coll_grid == 0) | pit_grid)
    else:
        walkable = inside_grid & (~solid_grid) & (~pit_grid) & (coll_grid == 0)

    door_coords = np.argwhere(((w0_grid >> 8) & 1) != 0)
    doors: list[DoorInfo] = []
    for r_np, c_np in door_coords:
        r, c = int(r_np), int(c_np)
        w0 = int(w0_grid[r, c])
        w1 = int(round(float(canvas[r, c, 1])))
        cx, cy = cell_center(c, r)
        direction = _infer_door_direction(c, r, inside_grid, grid_w, grid_h)
        doors.append(
            DoorInfo(
                col=c,
                row=r,
                x=cx,
                y=cy,
                open=bool((w0 >> 9) & 1),
                locked=bool((w0 >> 10) & 1),
                target_type=(w0 >> 11) & 63,
                visited=bool((w0 >> 17) & 1),
                clear=bool((w0 >> 18) & 1),
                variant=w1 & 63,
                state=(w1 >> 6) & 15,
                direction=direction,
            )
        )

    # Decode visible entities
    E = frame_dict["E"]
    enemies: list[EntityInfo] = []
    projectiles: list[EntityInfo] = []
    pickups: list[EntityInfo] = []
    minimap_room_clear = all(cur_clear_flags) if cur_clear_flags else None
    n_e = len(E)
    if n_e > 0:
        kinds_e = np.rint(E[:, _E_KIND]).astype(np.int32)
        types_e = np.rint(E[:, _E_TYPE]).astype(np.int32)
        nflags_e = np.rint(E[:, _E_NPC_FLAGS]).astype(np.int32)
        cdmg_e = E[:, _E_CDMG]

        # Fireplaces (33) and Movable TNT (292) have IsEnemy()==true (nf=1) in AB+ but are
        # never combat enemies and never shut doors.
        is_non_combat_prop = (types_e == 33) | (types_e == 292)

        # Mark ALL lit fireplaces (type=33, cdmg>0) as non-walkable so BFS routes around fire
        fire_idx = np.flatnonzero((types_e == 33) & (cdmg_e > 0.0))
        for fi_np in fire_idx:
            fi = int(fi_np)
            fc, fr = cell_of_pos(float(E[fi, _E_X]), float(E[fi, _E_Y]), grid_w, grid_h)
            if 0 <= fr < grid_h and 0 <= fc < grid_w:
                walkable[fr, fc] = False

        if minimap_room_clear is True:
            # In an already-cleared room, ignore unkillable traps/turrets (Grimaces, Spike Blocks, etc.)
            # whose npc_flags only has IsEnemy (bit 0) without vulnerable (bit 1) or door-shutting (bit 3).
            is_hostile = (~is_non_combat_prop) & (((nflags_e & 2) != 0) | ((nflags_e & 8) != 0))
        else:
            is_hostile = (~is_non_combat_prop) & (
                ((nflags_e & 2) != 0)
                | ((nflags_e & 8) != 0)
                | (((nflags_e & 1) != 0) & (kinds_e == V3.ENTITY_KIND["npc"]))
            )
        is_proj_e = (kinds_e == V3.ENTITY_KIND["projectile"]) | (kinds_e == V3.ENTITY_KIND["laser"])
        is_pick_e = kinds_e == V3.ENTITY_KIND["pickup"]

        relevant = np.flatnonzero(is_hostile | is_proj_e | is_pick_e)
        for i_np in relevant:
            i = int(i_np)
            row = E[i]
            kind = int(kinds_e[i])
            npc_flags = int(nflags_e[i])
            ent = EntityInfo(
                entity_type=int(round(float(row[_E_TYPE]))),
                variant=int(round(float(row[_E_VARIANT]))),
                subtype=int(round(float(row[_E_SUBTYPE]))),
                x=float(row[_E_X]),
                y=float(row[_E_Y]),
                vx=float(row[_E_VX]),
                vy=float(row[_E_VY]),
                size=float(row[_E_SIZE]),
                collision_damage=float(row[_E_CDMG]),
                kind=kind,
                npc_flags=npc_flags,
                boss_hp=float(row[_E_BOSS_HP]),
            )
            if is_hostile[i]:
                enemies.append(ent)
            elif is_proj_e[i]:
                projectiles.append(ent)
            else:
                pickups.append(ent)

    room_clear = minimap_room_clear if minimap_room_clear is not None else (len(enemies) == 0)

    return RoomSnapshot(
        dead=dead,
        player=player,
        room_id=tuple(sorted(cur_indices)),
        room_clear=room_clear,
        grid_w=grid_w,
        grid_h=grid_h,
        walkable=walkable,
        doors=tuple(doors),
        enemies=tuple(enemies),
        projectiles=tuple(projectiles),
        pickups=tuple(pickups),
        minimap=tuple(mm_cells),
    )


def decode_obs(obs: Mapping[str, Any]) -> RoomSnapshot:
    """Decode a Gymnasium IsaacRL/ABP-v0 observation or an unpacked visible-v3 dict."""
    if "P" in obs and "canvas" in obs and "minimap" in obs:
        return decode_v3_dict(obs)
    length = int(obs.get("length", 0))
    if length <= 0:
        return dead_snapshot()
    if _decode_gym_obs is None:
        raise ImportError(
            "Packed Gymnasium visible-v3 bytes require `isaac_bridge` (Linux AIsaac SDK). "
            "Pass an unpacked visible-v3 dict with keys 'P', 'canvas', 'minimap', 'E' instead."
        )
    return decode_v3_dict(_decode_gym_obs(obs))
