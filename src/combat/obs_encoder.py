"""Fast vectorized public visible-v3 observation encoder for L1 combat RL.

Strictly encodes public visible-v3 fields (P, local, E) plus previous factored
action and an M3-ready goal vector slot. Never reads privileged engine state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from isaac_bridge import schema_v3 as V3
from isaac_bridge.isaac_gym import decode as decode_gym_obs

from arbiter.obs import cell_center
from arbiter.protocol import GoalIntent, GoalKind

MAX_ENTITIES = 64
LOCAL_CHANNELS = 7
LOCAL_SIDE = V3.LOCAL_SIDE  # 9
PLAYER_DIM = 24
ENTITY_NUM_DIM = 22
PREV_ACTION_DIM = V3.HEAD_SIZES[0] + V3.HEAD_SIZES[1]  # 9 + 5 = 14
GOAL_DIM = 8  # 4 kind one-hot + rel_tx, rel_ty, dist, active
ENTITY_TYPE_BUCKETS = 1024
ENTITY_KIND_BUCKETS = 16

# Precomputed P column indices
_P_X = V3.col(V3.P_COLS, "x")
_P_Y = V3.col(V3.P_COLS, "y")
_P_VX = V3.col(V3.P_COLS, "vx")
_P_VY = V3.col(V3.P_COLS, "vy")
_P_HEARTS = V3.col(V3.P_COLS, "hearts")
_P_MAX_HEARTS = V3.col(V3.P_COLS, "max_hearts")
_P_SOUL = V3.col(V3.P_COLS, "soul")
_P_DAMAGE = V3.col(V3.P_COLS, "damage")
_P_FIRE_DELAY = V3.col(V3.P_COLS, "max_fire_delay")
_P_SHOT_SPEED = V3.col(V3.P_COLS, "shot_speed")
_P_RANGE = V3.col(V3.P_COLS, "range")
_P_MOVE_SPEED = V3.col(V3.P_COLS, "move_speed")
_P_CAN_FLY = V3.col(V3.P_COLS, "can_fly")
_P_INVULN = V3.col(V3.P_COLS, "invulnerable")
_P_CONTROLS = V3.col(V3.P_COLS, "controls")
_P_DEAD = V3.col(V3.P_COLS, "dead")
_P_STALL = V3.col(V3.P_COLS, "stall_share")
_P_GW = V3.col(V3.P_COLS, "grid_w")
_P_GH = V3.col(V3.P_COLS, "grid_h")

# Precomputed E column indices
_E_TYPE = V3.col(V3.E_COLS, "type")
_E_X = V3.col(V3.E_COLS, "x")
_E_Y = V3.col(V3.E_COLS, "y")
_E_VX = V3.col(V3.E_COLS, "vx")
_E_VY = V3.col(V3.E_COLS, "vy")
_E_SIZE = V3.col(V3.E_COLS, "size")
_E_CDMG = V3.col(V3.E_COLS, "cdmg")
_E_KIND = V3.col(V3.E_COLS, "kind")
_E_NPC_FLAGS = V3.col(V3.E_COLS, "npc_flags")
_E_BOSS_HP = V3.col(V3.E_COLS, "boss_hp")

_GOAL_KIND_INDEX = {
    GoalKind.CLEAR: 0,
    GoalKind.GOTO_CELL: 1,
    GoalKind.GOTO_DOOR: 2,
    GoalKind.HOLD: 3,
}


@dataclass(frozen=True)
class EncodedObs:
    """Single encoded combat frame (numpy arrays ready for batching/GPU upload)."""

    player: np.ndarray        # (PLAYER_DIM,) float32
    local: np.ndarray         # (LOCAL_CHANNELS, 9, 9) float32
    entities: np.ndarray      # (MAX_ENTITIES, ENTITY_NUM_DIM) float32
    entity_type: np.ndarray   # (MAX_ENTITIES,) int64
    entity_kind: np.ndarray   # (MAX_ENTITIES,) int64
    entity_mask: np.ndarray   # (MAX_ENTITIES,) bool
    prev_action: np.ndarray   # (PREV_ACTION_DIM,) float32
    goal: np.ndarray          # (GOAL_DIM,) float32
    aim_label: int            # 0=none, 1=UP, 2=RIGHT, 3=DOWN, 4=LEFT (public geometry aux target)


def encode_prev_action(move: int | None, shoot: int | None) -> np.ndarray:
    out = np.zeros(PREV_ACTION_DIM, dtype=np.float32)
    if move is not None and 0 <= move < 9:
        out[move] = 1.0
    if shoot is not None and 0 <= shoot < 5:
        out[9 + shoot] = 1.0
    return out


def encode_goal(goal: GoalIntent | None, px: float, py: float) -> np.ndarray:
    out = np.zeros(GOAL_DIM, dtype=np.float32)
    if goal is None:
        out[0] = 1.0  # default CLEAR
        return out
    out[_GOAL_KIND_INDEX[goal.kind]] = 1.0
    out[7] = 1.0
    if goal.target is not None:
        tx, ty = cell_center(goal.target[0], goal.target[1])
        dx = tx - px
        dy = ty - py
        dist = float(np.hypot(dx, dy))
        out[4] = float(np.clip(dx / 300.0, -4.0, 4.0))
        out[5] = float(np.clip(dy / 300.0, -4.0, 4.0))
        out[6] = float(np.clip(dist / 300.0, 0.0, 4.0))
    return out


def empty_encoded_obs(
    *,
    prev_move: int | None = None,
    prev_shoot: int | None = None,
    goal: GoalIntent | None = None,
) -> EncodedObs:
    return EncodedObs(
        player=np.zeros(PLAYER_DIM, dtype=np.float32),
        local=np.zeros((LOCAL_CHANNELS, LOCAL_SIDE, LOCAL_SIDE), dtype=np.float32),
        entities=np.zeros((MAX_ENTITIES, ENTITY_NUM_DIM), dtype=np.float32),
        entity_type=np.zeros(MAX_ENTITIES, dtype=np.int64),
        entity_kind=np.zeros(MAX_ENTITIES, dtype=np.int64),
        entity_mask=np.zeros(MAX_ENTITIES, dtype=bool),
        prev_action=encode_prev_action(prev_move, prev_shoot),
        goal=encode_goal(goal, 0.0, 0.0),
        aim_label=0,
    )


def _decode_local_patch(local_raw: np.ndarray, can_fly: bool) -> np.ndarray:
    """Vectorized 9x9 visible-v3 local patch bitfield decoding -> (7, 9, 9) float32."""
    w0 = np.rint(local_raw[:, :, 0]).astype(np.int32)
    inside = (w0 & 1).astype(np.float32)
    coll = (w0 >> 1) & 7
    solid = ((w0 >> 4) & 1).astype(np.float32)
    pit = ((w0 >> 5) & 1).astype(np.float32)
    destr = ((w0 >> 6) & 1).astype(np.float32)
    hazard = ((w0 >> 7) & 1).astype(np.float32)
    door_open = (((w0 >> 8) & 1) & ((w0 >> 9) & 1)).astype(np.float32)
    if can_fly:
        walkable = ((w0 & 1) == 1) & (((w0 >> 4) & 1) == 0) & ((coll == 0) | (((w0 >> 5) & 1) == 1))
    else:
        walkable = ((w0 & 1) == 1) & (((w0 >> 4) & 1) == 0) & (((w0 >> 5) & 1) == 0) & (coll == 0)
    return np.stack([inside, solid, pit, destr, hazard, door_open, walkable.astype(np.float32)], axis=0)


def encode_v3_dict(
    frame_dict: Mapping[str, np.ndarray],
    *,
    prev_move: int | None = None,
    prev_shoot: int | None = None,
    goal: GoalIntent | None = None,
) -> EncodedObs:
    """Encode an unpacked visible-v3 frame dict into fixed-shape RL tensors."""
    P = frame_dict["P"]
    if len(P) == 0:
        return empty_encoded_obs(prev_move=prev_move, prev_shoot=prev_shoot, goal=goal)
    p0 = P[0]
    if int(round(float(p0[_P_DEAD]))) != 0:
        return empty_encoded_obs(prev_move=prev_move, prev_shoot=prev_shoot, goal=goal)

    px = float(p0[_P_X])
    py = float(p0[_P_Y])
    pvx = float(p0[_P_VX])
    pvy = float(p0[_P_VY])
    gw = max(3.0, float(p0[_P_GW]))
    gh = max(3.0, float(p0[_P_GH]))
    can_fly = bool(int(round(float(p0[_P_CAN_FLY]))))

    # Local 9x9 terrain patch
    local_raw = frame_dict["local"][0] if "local" in frame_dict and len(frame_dict["local"]) > 0 else np.zeros((LOCAL_SIDE, LOCAL_SIDE, V3.ROOM_WORDS), dtype=np.float32)
    local = _decode_local_patch(local_raw, can_fly=can_fly)

    # Entities (vectorized)
    E = frame_dict["E"]
    n_ent = min(len(E), MAX_ENTITIES)
    ent_num = np.zeros((MAX_ENTITIES, ENTITY_NUM_DIM), dtype=np.float32)
    ent_type = np.zeros(MAX_ENTITIES, dtype=np.int64)
    ent_kind = np.zeros(MAX_ENTITIES, dtype=np.int64)
    ent_mask = np.zeros(MAX_ENTITIES, dtype=bool)

    enemy_count = 0
    proj_count = 0
    aim_label = 0

    if n_ent > 0:
        e_sub = E[:n_ent]
        ex = e_sub[:, _E_X]
        ey = e_sub[:, _E_Y]
        evx = e_sub[:, _E_VX]
        evy = e_sub[:, _E_VY]
        dx = ex - px
        dy = ey - py
        dist = np.hypot(dx, dy)
        safe_dist = np.maximum(dist, 1e-3)
        ux = dx / safe_dist
        uy = dy / safe_dist

        kinds = np.rint(e_sub[:, _E_KIND]).astype(np.int64)
        types = np.rint(e_sub[:, _E_TYPE]).astype(np.int64)
        nflags = np.rint(e_sub[:, _E_NPC_FLAGS]).astype(np.int64)

        is_enemy = ((nflags & 1) != 0).astype(np.float32)
        is_vuln = ((nflags & 2) != 0).astype(np.float32)
        is_boss = ((nflags & 4) != 0).astype(np.float32)
        can_shut = ((nflags & 8) != 0).astype(np.float32)

        is_proj = (kinds == V3.ENTITY_KIND["projectile"]).astype(np.float32)
        is_tear = (kinds == V3.ENTITY_KIND["tear"]).astype(np.float32)
        is_laser = (kinds == V3.ENTITY_KIND["laser"]).astype(np.float32)
        is_pickup = (kinds == V3.ENTITY_KIND["pickup"]).astype(np.float32)

        aligned_h = np.exp(-np.abs(dy) / 28.0).astype(np.float32)
        aligned_v = np.exp(-np.abs(dx) / 28.0).astype(np.float32)

        ent_num[:n_ent, 0] = np.clip(dx / 200.0, -8.0, 8.0)
        ent_num[:n_ent, 1] = np.clip(dy / 200.0, -8.0, 8.0)
        ent_num[:n_ent, 2] = np.clip(dist / 300.0, 0.0, 8.0)
        ent_num[:n_ent, 3] = ux
        ent_num[:n_ent, 4] = uy
        ent_num[:n_ent, 5] = np.clip(evx / 10.0, -8.0, 8.0)
        ent_num[:n_ent, 6] = np.clip(evy / 10.0, -8.0, 8.0)
        ent_num[:n_ent, 7] = np.clip((evx - pvx) / 10.0, -8.0, 8.0)
        ent_num[:n_ent, 8] = np.clip((evy - pvy) / 10.0, -8.0, 8.0)
        ent_num[:n_ent, 9] = np.clip(e_sub[:, _E_SIZE] / 20.0, 0.0, 8.0)
        ent_num[:n_ent, 10] = np.clip(e_sub[:, _E_CDMG] / 2.0, 0.0, 8.0)
        ent_num[:n_ent, 11] = np.clip(e_sub[:, _E_BOSS_HP], 0.0, 1.0)
        ent_num[:n_ent, 12] = is_enemy
        ent_num[:n_ent, 13] = is_vuln
        ent_num[:n_ent, 14] = is_boss
        ent_num[:n_ent, 15] = can_shut
        ent_num[:n_ent, 16] = is_proj
        ent_num[:n_ent, 17] = is_tear
        ent_num[:n_ent, 18] = is_laser
        ent_num[:n_ent, 19] = is_pickup
        ent_num[:n_ent, 20] = aligned_h
        ent_num[:n_ent, 21] = aligned_v

        ent_type[:n_ent] = np.where((types >= 0) & (types < ENTITY_TYPE_BUCKETS), types, ENTITY_TYPE_BUCKETS - 1)
        ent_kind[:n_ent] = np.where((kinds >= 0) & (kinds < ENTITY_KIND_BUCKETS), kinds, ENTITY_KIND_BUCKETS - 1)
        ent_mask[:n_ent] = True

        hostile_mask = (is_vuln > 0.5) | (can_shut > 0.5) | ((is_enemy > 0.5) & (kinds == V3.ENTITY_KIND["npc"]))
        enemy_count = int(hostile_mask.sum())
        proj_count = int(((is_proj > 0.5) | (is_laser > 0.5)).sum())

        # Public geometry auxiliary aim label: cardinal direction to closest vulnerable enemy
        vuln_idx = np.where(is_vuln > 0.5)[0]
        if vuln_idx.size == 0:
            vuln_idx = np.where(hostile_mask)[0]
        if vuln_idx.size > 0:
            best = vuln_idx[int(np.argmin(dist[vuln_idx]))]
            bdx = float(dx[best])
            bdy = float(dy[best])
            if abs(bdx) >= abs(bdy):
                aim_label = 2 if bdx > 0 else 4  # SHOOTRIGHT / SHOOTLEFT
            else:
                aim_label = 3 if bdy > 0 else 1  # SHOOTDOWN / SHOOTUP

    # Distance to interior room walls (interior spans [CELL, (gw-1)*CELL] x [CELL, (gh-1)*CELL])
    left_d = (px - V3.CELL) / 520.0
    right_d = ((gw - 1.0) * V3.CELL - px) / 520.0
    top_d = (py - V3.CELL) / 520.0
    bot_d = ((gh - 1.0) * V3.CELL - py) / 520.0

    player = np.array(
        [
            px / 520.0,
            py / 520.0,
            pvx / 10.0,
            pvy / 10.0,
            float(p0[_P_HEARTS]) / 12.0,
            float(p0[_P_MAX_HEARTS]) / 12.0,
            float(p0[_P_SOUL]) / 12.0,
            1.0 if can_fly else 0.0,
            float(p0[_P_INVULN]),
            float(p0[_P_CONTROLS]),
            float(p0[_P_DAMAGE]) / 10.0,
            float(p0[_P_FIRE_DELAY]) / 20.0,
            float(p0[_P_SHOT_SPEED]) / 2.0,
            float(p0[_P_RANGE]) / 500.0,
            float(p0[_P_MOVE_SPEED]) / 2.0,
            gw / 28.0,
            gh / 16.0,
            float(p0[_P_STALL]),
            left_d,
            right_d,
            top_d,
            bot_d,
            enemy_count / 16.0,
            proj_count / 32.0,
        ],
        dtype=np.float32,
    )
    player = np.clip(np.nan_to_num(player, nan=0.0, posinf=8.0, neginf=-8.0), -8.0, 8.0)

    return EncodedObs(
        player=player,
        local=local,
        entities=ent_num,
        entity_type=ent_type,
        entity_kind=ent_kind,
        entity_mask=ent_mask,
        prev_action=encode_prev_action(prev_move, prev_shoot),
        goal=encode_goal(goal, px, py),
        aim_label=aim_label,
    )


def encode_obs(
    obs: Mapping[str, Any],
    *,
    prev_move: int | None = None,
    prev_shoot: int | None = None,
    goal: GoalIntent | None = None,
) -> EncodedObs:
    """Encode a live Gymnasium observation or unpacked visible-v3 dict."""
    if "P" in obs and "E" in obs:
        return encode_v3_dict(obs, prev_move=prev_move, prev_shoot=prev_shoot, goal=goal)
    length = int(obs.get("length", 0))
    if length <= 0:
        return empty_encoded_obs(prev_move=prev_move, prev_shoot=prev_shoot, goal=goal)
    return encode_v3_dict(decode_gym_obs(obs), prev_move=prev_move, prev_shoot=prev_shoot, goal=goal)


def encode_batch_obs(
    vec_obs: Mapping[str, np.ndarray],
    prev_moves: Sequence[int | None],
    prev_shoots: Sequence[int | None],
    goals: Sequence[GoalIntent | None] | None = None,
) -> dict[str, np.ndarray]:
    """Encode a vectorized IsaacBatch observation dict into contiguous numpy batch arrays."""
    frames = vec_obs["frame"]
    lengths = vec_obs["length"]
    n = len(lengths)
    player = np.empty((n, PLAYER_DIM), dtype=np.float32)
    local = np.empty((n, LOCAL_CHANNELS, LOCAL_SIDE, LOCAL_SIDE), dtype=np.float32)
    entities = np.empty((n, MAX_ENTITIES, ENTITY_NUM_DIM), dtype=np.float32)
    entity_type = np.empty((n, MAX_ENTITIES), dtype=np.int64)
    entity_kind = np.empty((n, MAX_ENTITIES), dtype=np.int64)
    entity_mask = np.empty((n, MAX_ENTITIES), dtype=bool)
    prev_action = np.empty((n, PREV_ACTION_DIM), dtype=np.float32)
    goal = np.empty((n, GOAL_DIM), dtype=np.float32)
    aim_label = np.empty((n,), dtype=np.int64)

    for i in range(n):
        g = None if goals is None else goals[i]
        enc = encode_obs(
            {"frame": frames[i], "length": int(lengths[i])},
            prev_move=prev_moves[i],
            prev_shoot=prev_shoots[i],
            goal=g,
        )
        player[i] = enc.player
        local[i] = enc.local
        entities[i] = enc.entities
        entity_type[i] = enc.entity_type
        entity_kind[i] = enc.entity_kind
        entity_mask[i] = enc.entity_mask
        prev_action[i] = enc.prev_action
        goal[i] = enc.goal
        aim_label[i] = enc.aim_label

    return {
        "player": player,
        "local": local,
        "entities": entities,
        "entity_type": entity_type,
        "entity_kind": entity_kind,
        "entity_mask": entity_mask,
        "prev_action": prev_action,
        "goal": goal,
        "aim_label": aim_label,
    }
