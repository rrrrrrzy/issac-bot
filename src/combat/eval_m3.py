"""M3 comprehensive holdout evaluation suite on unseen real AB+ rooms:
  1. Combat CLEAR across unseen normal_1x1, normal_large (2x1/1x2/2x2), Boss, and Miniboss rooms
  2. GOTO_CELL on unseen combat rooms + unseen cleared large-obstacle rooms
  3. HOLD survival & zone adherence on unseen combat rooms
  4. Mid-episode goal switching: cell -> opposite cell, clear -> goto_cell detour -> clear
  5. Counterfactual enemy-type/variant/telegraph policy sensitivity check
  6. M1 Arbiter end-to-end live intervention demo + cross-process ABPS replay verification
"""
from __future__ import annotations

from contextlib import closing
import math
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from isaac_bridge import schema_v3 as V3
from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.isaac_gym import ENV_ID
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import action_code

from arbiter import (
    Arbiter,
    ArbiterConfig,
    ArbiterMode,
    CombatStyle,
    EventLog,
    GoalIntent,
    GoalKind,
    MaskIntent,
    decode_obs,
    save_episode_bundle,
    verify_episode_bundle,
)
from arbiter.obs import RoomSnapshot, cell_center
from arbiter.stubs import ScriptedMacroPolicy

from .goals import (
    bfs_distance_map,
    bfs_from_player,
    geodesic_distance_px,
    is_cell_reached,
    sample_reachable_cell,
)
from .obs_encoder import encode_v3_dict
from .policy import CombatPolicy
from .policy_adapter import RLCombatPolicy
from .ppo_m3 import encode_from_unpacked, unpack_batch_snapshots
from .room_catalog import GotoRoomSlot, RoomCatalog, RoomSpec


def _obs_to_device(obs_np: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "player": torch.as_tensor(obs_np["player"], dtype=torch.float32, device=device),
        "canvas": torch.as_tensor(obs_np["canvas"], dtype=torch.float32, device=device),
        "entities": torch.as_tensor(obs_np["entities"], dtype=torch.float32, device=device),
        "entity_type": torch.as_tensor(obs_np["entity_type"], dtype=torch.long, device=device),
        "entity_variant": torch.as_tensor(obs_np["entity_variant"], dtype=torch.long, device=device),
        "entity_kind": torch.as_tensor(obs_np["entity_kind"], dtype=torch.long, device=device),
        "entity_anim": torch.as_tensor(obs_np["entity_anim"], dtype=torch.long, device=device),
        "entity_mask": torch.as_tensor(obs_np["entity_mask"], dtype=torch.bool, device=device),
        "prev_action": torch.as_tensor(obs_np["prev_action"], dtype=torch.float32, device=device),
        "goal": torch.as_tensor(obs_np["goal"], dtype=torch.float32, device=device),
    }


def _player_hp(snap: RoomSnapshot) -> float:
    if snap.dead or snap.player is None:
        return 0.0
    return float(snap.player.hearts + snap.player.soul)


def _pick_distant_cell(
    snap: RoomSnapshot,
    rng: np.random.Generator,
    *,
    min_dist_cells: int = 4,
    max_dist_cells: int | None = None,
    far_from: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    if snap.dead or snap.player is None:
        return None
    dmap = bfs_from_player(snap)
    gw, gh = snap.grid_w, snap.grid_h
    cands: list[tuple[float, tuple[int, int]]] = []
    for r in range(1, gh - 1):
        for c in range(1, gw - 1):
            d = float(dmap[r, c])
            if (
                math.isfinite(d)
                and d >= min_dist_cells
                and (max_dist_cells is None or d <= max_dist_cells)
                and bool(snap.walkable[r, c])
            ):
                score = d
                if far_from is not None:
                    score += 1.5 * (abs(c - far_from[0]) + abs(r - far_from[1]))
                cands.append((score, (c, r)))
    if not cands:
        return sample_reachable_cell(snap, rng, min_dist_cells=2, exclude_target=far_from)
    cands.sort(key=lambda x: x[0], reverse=True)
    top_k = cands[: max(1, min(6, len(cands)))]
    return top_k[int(rng.integers(0, len(top_k)))][1]


def _make_starts(rooms: Sequence[RoomSpec], *, seed_base: int, cleared: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "goto": {
                "command": r.command,
                "seed": seed_base + idx * 97 + r.variant,
                "cleared": cleared,
                "player_hp": 6,
            },
            "park": False,
        }
        for idx, r in enumerate(rooms)
    ]


def evaluate_clear_rooms(
    *,
    rooms: Sequence[RoomSpec],
    policy: CombatPolicy,
    style: CombatStyle = CombatStyle.STEADY,
    device: str | torch.device = "cuda",
    deterministic: bool = True,
    num_workers: int = 8,
    horizon: int = 320,
    port: int = 28700,
    seed_base: int = 10000,
) -> dict[str, Any]:
    """Evaluate CLEAR performance across a list of unseen real AB+ rooms under `style`."""
    if not rooms:
        return {"episodes": 0}
    dev = torch.device(device)
    policy = policy.to(dev).eval()
    room_list = list(rooms)
    n_workers = max(1, min(int(num_workers), len(room_list)))
    records: list[dict[str, Any]] = []

    with IsaacBatch(
        n_workers, port=port, task="floor", horizon=horizon + 16, profile=None, copy=False, slot_cls=GotoRoomSlot
    ) as vec:
        for batch_start in range(0, len(room_list), n_workers):
            batch_rooms = room_list[batch_start : batch_start + n_workers]
            active_n = len(batch_rooms)
            padded = batch_rooms + [batch_rooms[0]] * (n_workers - active_n)
            vec_obs, _ = vec.reset(options={"starts": _make_starts(padded, seed_base=seed_base + batch_start, cleared=False)})
            raws, snaps = unpack_batch_snapshots(vec_obs)

            goals: list[GoalIntent | None] = [GoalIntent(kind=GoalKind.CLEAR, timeout_frames=None, style=style)] * n_workers
            styles_b: list[CombatStyle] = [style] * n_workers
            finished = np.zeros(n_workers, dtype=bool)
            finished[active_n:] = True
            prev_hp = [_player_hp(s) for s in snaps]
            hurts = np.zeros(n_workers, dtype=np.float32)
            steps = np.zeros(n_workers, dtype=np.int64)
            noshoot_cnt = np.zeros(n_workers, dtype=np.int64)
            move_pairs = np.zeros(n_workers, dtype=np.int64)
            move_flips = np.zeros(n_workers, dtype=np.int64)
            prev_moves: list[int | None] = [None] * n_workers
            prev_shoots: list[int | None] = [None] * n_workers
            hidden = policy.init_hidden(n_workers, dev)
            slot_res: dict[int, dict[str, Any]] = {}

            while not finished.all():
                obs_np = encode_from_unpacked(raws, prev_moves, prev_shoots, goals, styles_b)
                m_t, s_t, _, _, hidden = policy.act(_obs_to_device(obs_np, dev), hidden, deterministic=deterministic)
                moves = m_t.cpu().numpy()
                shoots = s_t.cpu().numpy()

                live_ids = [i for i in range(n_workers) if not finished[i]]
                live_codes = [action_code(int(moves[i]), int(shoots[i]), 0, 0, 0, 0) for i in live_ids]
                vec.submit_step(live_ids, live_codes)
                ready = vec.receive(minimum=len(live_ids))
                vec_obs = vec.observations
                next_raws, next_snaps = unpack_batch_snapshots(vec_obs)

                for i, _r, term, trunc, info in ready:
                    m_i = int(moves[i])
                    s_i = int(shoots[i])
                    if s_i == 0:
                        noshoot_cnt[i] += 1
                    if prev_moves[i] is not None:
                        move_pairs[i] += 1
                        if m_i != prev_moves[i]:
                            move_flips[i] += 1
                    prev_moves[i] = m_i
                    prev_shoots[i] = s_i
                    steps[i] += 1
                    ns = next_snaps[i]
                    hp_now = _player_hp(ns)
                    hurts[i] += max(0.0, prev_hp[i] - hp_now)
                    prev_hp[i] = hp_now

                    dead = bool(info.get("death", False)) or ns.dead
                    cleared = (not dead) and ns.room_clear and len(ns.active_enemies) == 0
                    room_changed = bool(snaps[i].room_id) and bool(ns.room_id) and ns.room_id != snaps[i].room_id

                    if cleared or dead or room_changed or term or trunc or steps[i] >= horizon:
                        finished[i] = True
                        spec = padded[i]
                        slot_res[i] = {
                            "room_id": spec.room_id,
                            "category": spec.category,
                            "name": spec.name,
                            "cleared": bool(cleared),
                            "dead": bool(dead),
                            "timeout": bool(not cleared and not dead and not room_changed),
                            "steps": int(steps[i]),
                            "hurt": round(float(hurts[i]), 2),
                            "move_flip_rate": round(float(move_flips[i]) / max(1, int(move_pairs[i])), 4),
                            "noshoot_frac": round(float(noshoot_cnt[i]) / max(1, int(steps[i])), 4),
                        }
                    raws[i] = next_raws[i]
                    snaps[i] = ns

            for i in range(active_n):
                if i in slot_res:
                    records.append(slot_res[i])

    clr_steps = [r["steps"] for r in records if r["cleared"]]
    no_hit_clears = [1.0 if (r["cleared"] and r["hurt"] <= 1e-4) else 0.0 for r in records]
    return {
        "style": style.value,
        "episodes": len(records),
        "clear_rate": round(float(np.mean([1.0 if r["cleared"] else 0.0 for r in records])), 4) if records else 0.0,
        "no_hit_clear_rate": round(float(np.mean(no_hit_clears)), 4) if records else 0.0,
        "death_rate": round(float(np.mean([1.0 if r["dead"] else 0.0 for r in records])), 4) if records else 0.0,
        "timeout_rate": round(float(np.mean([1.0 if r["timeout"] else 0.0 for r in records])), 4) if records else 0.0,
        "mean_hurt": round(float(np.mean([r["hurt"] for r in records])), 3) if records else 0.0,
        "mean_steps": round(float(np.mean([r["steps"] for r in records])), 1) if records else 0.0,
        "clear_steps_mean": round(float(np.mean(clr_steps)), 1) if clr_steps else None,
        "mean_move_flip_rate": round(float(np.mean([r["move_flip_rate"] for r in records])), 4) if records else 0.0,
        "mean_noshoot_frac": round(float(np.mean([r["noshoot_frac"] for r in records])), 4) if records else 0.0,
        "records": records,
    }


def evaluate_goto_cell_rooms(
    *,
    rooms: Sequence[RoomSpec],
    policy: CombatPolicy,
    cleared_scene: bool = False,
    device: str | torch.device = "cuda",
    deterministic: bool = True,
    num_workers: int = 8,
    max_steps: int = 90,
    port: int = 28720,
    seed_base: int = 20000,
) -> dict[str, Any]:
    """Evaluate GOTO_CELL arrival across unseen real rooms (combat or cleared obstacle rooms)."""
    if not rooms:
        return {"episodes": 0}
    dev = torch.device(device)
    policy = policy.to(dev).eval()
    room_list = list(rooms)
    n_workers = max(1, min(int(num_workers), len(room_list)))
    records: list[dict[str, Any]] = []

    with IsaacBatch(
        n_workers, port=port, task="floor", horizon=max_steps + 16, profile=None, copy=False, slot_cls=GotoRoomSlot
    ) as vec:
        for batch_start in range(0, len(room_list), n_workers):
            batch_rooms = room_list[batch_start : batch_start + n_workers]
            active_n = len(batch_rooms)
            padded = batch_rooms + [batch_rooms[0]] * (n_workers - active_n)
            vec_obs, _ = vec.reset(
                options={"starts": _make_starts(padded, seed_base=seed_base + batch_start, cleared=cleared_scene)}
            )
            raws, snaps = unpack_batch_snapshots(vec_obs)

            goals: list[GoalIntent | None] = [None] * n_workers
            targets: list[tuple[int, int] | None] = [None] * n_workers
            finished = np.zeros(n_workers, dtype=bool)
            finished[active_n:] = True
            prev_hp = [_player_hp(s) for s in snaps]
            hurts = np.zeros(n_workers, dtype=np.float32)
            steps = np.zeros(n_workers, dtype=np.int64)
            prev_moves: list[int | None] = [None] * n_workers
            prev_shoots: list[int | None] = [None] * n_workers
            hidden = policy.init_hidden(n_workers, dev)
            slot_res: dict[int, dict[str, Any]] = {}

            for i in range(active_n):
                rng_i = np.random.default_rng(seed_base + batch_start + i)
                cell = _pick_distant_cell(snaps[i], rng_i, min_dist_cells=5)
                if cell is None:
                    finished[i] = True
                    continue
                targets[i] = cell
                goals[i] = GoalIntent(kind=GoalKind.GOTO_CELL, target=cell, timeout_frames=max_steps * 4)

            while not finished.all():
                obs_np = encode_from_unpacked(raws, prev_moves, prev_shoots, goals)
                m_t, s_t, _, _, hidden = policy.act(_obs_to_device(obs_np, dev), hidden, deterministic=deterministic)
                moves = m_t.cpu().numpy()
                shoots = s_t.cpu().numpy()

                live_ids = [i for i in range(n_workers) if not finished[i]]
                live_codes = [action_code(int(moves[i]), int(shoots[i]), 0, 0, 0, 0) for i in live_ids]
                vec.submit_step(live_ids, live_codes)
                ready = vec.receive(minimum=len(live_ids))
                vec_obs = vec.observations
                next_raws, next_snaps = unpack_batch_snapshots(vec_obs)

                for i, _r, term, trunc, info in ready:
                    prev_moves[i] = int(moves[i])
                    prev_shoots[i] = int(shoots[i])
                    steps[i] += 1
                    ns = next_snaps[i]
                    hp_now = _player_hp(ns)
                    hurts[i] += max(0.0, prev_hp[i] - hp_now)
                    prev_hp[i] = hp_now

                    room_changed = bool(snaps[i].room_id) and bool(ns.room_id) and ns.room_id != snaps[i].room_id
                    dead = bool(info.get("death", False)) or ns.dead
                    tcell = targets[i]
                    reached = (not dead) and (not room_changed) and (tcell is not None) and is_cell_reached(ns, tcell)

                    if reached or dead or room_changed or term or trunc or steps[i] >= max_steps:
                        finished[i] = True
                        slot_res[i] = {
                            "room_id": padded[i].room_id,
                            "category": padded[i].category,
                            "reached": bool(reached),
                            "dead": bool(dead),
                            "steps": int(steps[i]),
                            "hurt": round(float(hurts[i]), 2),
                        }
                    raws[i] = next_raws[i]
                    snaps[i] = ns

            for i in range(active_n):
                if i in slot_res:
                    records.append(slot_res[i])

    arr_steps = [r["steps"] for r in records if r["reached"]]
    return {
        "episodes": len(records),
        "arrival_rate": round(float(np.mean([1.0 if r["reached"] else 0.0 for r in records])), 4) if records else 0.0,
        "survival_rate": round(float(np.mean([0.0 if r["dead"] else 1.0 for r in records])), 4) if records else 0.0,
        "mean_steps": round(float(np.mean([r["steps"] for r in records])), 1) if records else 0.0,
        "mean_arrival_steps": round(float(np.mean(arr_steps)), 1) if arr_steps else None,
        "mean_hurt": round(float(np.mean([r["hurt"] for r in records])), 3) if records else 0.0,
        "records": records,
    }


def evaluate_hold_rooms(
    *,
    rooms: Sequence[RoomSpec],
    policy: CombatPolicy,
    device: str | torch.device = "cuda",
    deterministic: bool = True,
    num_workers: int = 8,
    hold_steps: int = 30,
    zone_px: float = 72.0,
    min_zone_frac: float = 0.70,
    port: int = 28740,
    seed_base: int = 30000,
) -> dict[str, Any]:
    """Evaluate HOLD survival & zone adherence across unseen combat rooms."""
    if not rooms:
        return {"episodes": 0}
    dev = torch.device(device)
    policy = policy.to(dev).eval()
    room_list = list(rooms)
    n_workers = max(1, min(int(num_workers), len(room_list)))
    records: list[dict[str, Any]] = []

    with IsaacBatch(
        n_workers, port=port, task="floor", horizon=hold_steps + 16, profile=None, copy=False, slot_cls=GotoRoomSlot
    ) as vec:
        for batch_start in range(0, len(room_list), n_workers):
            batch_rooms = room_list[batch_start : batch_start + n_workers]
            active_n = len(batch_rooms)
            padded = batch_rooms + [batch_rooms[0]] * (n_workers - active_n)
            vec_obs, _ = vec.reset(options={"starts": _make_starts(padded, seed_base=seed_base + batch_start, cleared=False)})
            raws, snaps = unpack_batch_snapshots(vec_obs)

            goals: list[GoalIntent | None] = [None] * n_workers
            anchors_xy: list[tuple[float, float]] = [(0.0, 0.0)] * n_workers
            finished = np.zeros(n_workers, dtype=bool)
            finished[active_n:] = True
            prev_hp = [_player_hp(s) for s in snaps]
            hurts = np.zeros(n_workers, dtype=np.float32)
            steps = np.zeros(n_workers, dtype=np.int64)
            in_zone = np.zeros(n_workers, dtype=np.int64)
            dist_sum = np.zeros(n_workers, dtype=np.float64)
            prev_moves: list[int | None] = [None] * n_workers
            prev_shoots: list[int | None] = [None] * n_workers
            hidden = policy.init_hidden(n_workers, dev)
            slot_res: dict[int, dict[str, Any]] = {}

            for i in range(active_n):
                p = snaps[i].player
                if p is None:
                    finished[i] = True
                    continue
                anchors_xy[i] = cell_center(p.col, p.row)
                goals[i] = GoalIntent(kind=GoalKind.HOLD, target=(p.col, p.row), timeout_frames=hold_steps * 4)

            while not finished.all():
                obs_np = encode_from_unpacked(raws, prev_moves, prev_shoots, goals)
                m_t, s_t, _, _, hidden = policy.act(_obs_to_device(obs_np, dev), hidden, deterministic=deterministic)
                moves = m_t.cpu().numpy()
                shoots = s_t.cpu().numpy()

                live_ids = [i for i in range(n_workers) if not finished[i]]
                live_codes = [action_code(int(moves[i]), int(shoots[i]), 0, 0, 0, 0) for i in live_ids]
                vec.submit_step(live_ids, live_codes)
                ready = vec.receive(minimum=len(live_ids))
                vec_obs = vec.observations
                next_raws, next_snaps = unpack_batch_snapshots(vec_obs)

                for i, _r, term, trunc, info in ready:
                    prev_moves[i] = int(moves[i])
                    prev_shoots[i] = int(shoots[i])
                    steps[i] += 1
                    ns = next_snaps[i]
                    hp_now = _player_hp(ns)
                    hurts[i] += max(0.0, prev_hp[i] - hp_now)
                    prev_hp[i] = hp_now

                    room_changed = bool(snaps[i].room_id) and bool(ns.room_id) and ns.room_id != snaps[i].room_id
                    dead = bool(info.get("death", False)) or ns.dead
                    if not dead and ns.player is not None:
                        d_px = math.hypot(ns.player.x - anchors_xy[i][0], ns.player.y - anchors_xy[i][1])
                        dist_sum[i] += d_px
                        if d_px <= zone_px:
                            in_zone[i] += 1

                    if dead or room_changed or term or trunc or steps[i] >= hold_steps:
                        finished[i] = True
                        zf = float(in_zone[i]) / max(1, int(steps[i]))
                        succ = (not dead) and (not room_changed) and (steps[i] >= hold_steps) and (zf >= min_zone_frac)
                        slot_res[i] = {
                            "room_id": padded[i].room_id,
                            "success": bool(succ),
                            "dead": bool(dead),
                            "zone_frac": round(zf, 4),
                            "mean_dist_px": round(float(dist_sum[i] / max(1, int(steps[i]))), 1),
                            "hurt": round(float(hurts[i]), 2),
                        }
                    raws[i] = next_raws[i]
                    snaps[i] = ns

            for i in range(active_n):
                if i in slot_res:
                    records.append(slot_res[i])

    return {
        "episodes": len(records),
        "success_rate": round(float(np.mean([1.0 if r["success"] else 0.0 for r in records])), 4) if records else 0.0,
        "survival_rate": round(float(np.mean([0.0 if r["dead"] else 1.0 for r in records])), 4) if records else 0.0,
        "mean_zone_frac": round(float(np.mean([r["zone_frac"] for r in records])), 4) if records else 0.0,
        "mean_dist_px": round(float(np.mean([r["mean_dist_px"] for r in records])), 1) if records else 0.0,
        "mean_hurt": round(float(np.mean([r["hurt"] for r in records])), 3) if records else 0.0,
        "records": records,
    }


def evaluate_mid_switch_cell_to_cell_rooms(
    *,
    rooms: Sequence[RoomSpec],
    policy: CombatPolicy,
    device: str | torch.device = "cuda",
    deterministic: bool = True,
    num_workers: int = 8,
    switch_step: int = 8,
    post_switch_horizon: int = 85,
    port: int = 28760,
    seed_base: int = 40000,
) -> dict[str, Any]:
    """Mid-episode switch test: start GOTO_CELL(A), switch mid-flight to opposite GOTO_CELL(B)."""
    if not rooms:
        return {"episodes": 0}
    dev = torch.device(device)
    policy = policy.to(dev).eval()
    room_list = list(rooms)
    n_workers = max(1, min(int(num_workers), len(room_list)))
    records: list[dict[str, Any]] = []
    max_total = switch_step + post_switch_horizon

    with IsaacBatch(
        n_workers, port=port, task="floor", horizon=max_total + 16, profile=None, copy=False, slot_cls=GotoRoomSlot
    ) as vec:
        for batch_start in range(0, len(room_list), n_workers):
            batch_rooms = room_list[batch_start : batch_start + n_workers]
            active_n = len(batch_rooms)
            padded = batch_rooms + [batch_rooms[0]] * (n_workers - active_n)
            vec_obs, _ = vec.reset(options={"starts": _make_starts(padded, seed_base=seed_base + batch_start, cleared=False)})
            raws, snaps = unpack_batch_snapshots(vec_obs)

            goals: list[GoalIntent | None] = [None] * n_workers
            cell_a: list[tuple[int, int] | None] = [None] * n_workers
            cell_b: list[tuple[int, int] | None] = [None] * n_workers
            b_dmap: list[np.ndarray | None] = [None] * n_workers
            b_dist_at_switch = np.zeros(n_workers, dtype=np.float32)
            b_min_dist_6 = np.full(n_workers, np.inf, dtype=np.float32)
            switched = np.zeros(n_workers, dtype=bool)
            post_steps = np.zeros(n_workers, dtype=np.int64)
            steps = np.zeros(n_workers, dtype=np.int64)
            finished = np.zeros(n_workers, dtype=bool)
            finished[active_n:] = True
            prev_hp = [_player_hp(s) for s in snaps]
            hurts = np.zeros(n_workers, dtype=np.float32)
            prev_moves: list[int | None] = [None] * n_workers
            prev_shoots: list[int | None] = [None] * n_workers
            hidden = policy.init_hidden(n_workers, dev)
            slot_res: dict[int, dict[str, Any]] = {}

            for i in range(active_n):
                rng_i = np.random.default_rng(seed_base + batch_start + i)
                ca = _pick_distant_cell(snaps[i], rng_i, min_dist_cells=5)
                if ca is None:
                    finished[i] = True
                    continue
                cell_a[i] = ca
                goals[i] = GoalIntent(kind=GoalKind.GOTO_CELL, target=ca, timeout_frames=max_total * 4)

            while not finished.all():
                obs_np = encode_from_unpacked(raws, prev_moves, prev_shoots, goals)
                m_t, s_t, _, _, hidden = policy.act(_obs_to_device(obs_np, dev), hidden, deterministic=deterministic)
                moves = m_t.cpu().numpy()
                shoots = s_t.cpu().numpy()

                live_ids = [i for i in range(n_workers) if not finished[i]]
                live_codes = [action_code(int(moves[i]), int(shoots[i]), 0, 0, 0, 0) for i in live_ids]
                vec.submit_step(live_ids, live_codes)
                ready = vec.receive(minimum=len(live_ids))
                vec_obs = vec.observations
                next_raws, next_snaps = unpack_batch_snapshots(vec_obs)

                for i, _r, term, trunc, info in ready:
                    prev_moves[i] = int(moves[i])
                    prev_shoots[i] = int(shoots[i])
                    steps[i] += 1
                    ns = next_snaps[i]
                    hp_now = _player_hp(ns)
                    hurts[i] += max(0.0, prev_hp[i] - hp_now)
                    prev_hp[i] = hp_now

                    room_changed = bool(snaps[i].room_id) and bool(ns.room_id) and ns.room_id != snaps[i].room_id
                    dead = bool(info.get("death", False)) or ns.dead

                    if dead or room_changed or term or trunc:
                        finished[i] = True
                        slot_res[i] = {
                            "room_id": padded[i].room_id,
                            "switched": bool(switched[i]),
                            "turned_toward_b": bool(switched[i] and (b_dist_at_switch[i] - b_min_dist_6[i]) >= 20.0),
                            "reached_b": False,
                            "dead": bool(dead),
                            "post_steps": int(post_steps[i]),
                            "hurt": round(float(hurts[i]), 2),
                        }
                    elif not switched[i]:
                        if steps[i] >= switch_step or (cell_a[i] is not None and is_cell_reached(ns, cell_a[i])):
                            rng_i = np.random.default_rng(seed_base + 9999 + batch_start + i)
                            cb = _pick_distant_cell(ns, rng_i, min_dist_cells=4, far_from=cell_a[i])
                            if cb is None:
                                finished[i] = True
                            else:
                                cell_b[i] = cb
                                b_dmap[i] = bfs_distance_map(ns, cb, allow_target_wall=False)
                                b_dist_at_switch[i] = geodesic_distance_px(ns, b_dmap[i], cb)
                                b_min_dist_6[i] = b_dist_at_switch[i]
                                goals[i] = GoalIntent(kind=GoalKind.GOTO_CELL, target=cb, timeout_frames=post_switch_horizon * 4)
                                switched[i] = True
                    else:
                        post_steps[i] += 1
                        assert cell_b[i] is not None and b_dmap[i] is not None
                        cur_d = geodesic_distance_px(ns, b_dmap[i], cell_b[i])
                        if post_steps[i] <= 6 and cur_d < b_min_dist_6[i]:
                            b_min_dist_6[i] = cur_d
                        reached_b = is_cell_reached(ns, cell_b[i])
                        if reached_b or post_steps[i] >= post_switch_horizon:
                            finished[i] = True
                            slot_res[i] = {
                                "room_id": padded[i].room_id,
                                "switched": True,
                                "turned_toward_b": bool((b_dist_at_switch[i] - b_min_dist_6[i]) >= 20.0 or reached_b),
                                "reached_b": bool(reached_b),
                                "dead": False,
                                "post_steps": int(post_steps[i]),
                                "hurt": round(float(hurts[i]), 2),
                            }

                    raws[i] = next_raws[i]
                    snaps[i] = ns

            for i in range(active_n):
                if i in slot_res:
                    records.append(slot_res[i])

    valid = [r for r in records if r["switched"]]
    succ_steps = [r["post_steps"] for r in valid if r["reached_b"]]
    return {
        "episodes": len(valid),
        "turn_response_rate": round(float(np.mean([1.0 if r["turned_toward_b"] else 0.0 for r in valid])), 4) if valid else 0.0,
        "new_goal_arrival_rate": round(float(np.mean([1.0 if r["reached_b"] else 0.0 for r in valid])), 4) if valid else 0.0,
        "survival_rate": round(float(np.mean([0.0 if r["dead"] else 1.0 for r in valid])), 4) if valid else 0.0,
        "mean_post_switch_steps": round(float(np.mean(succ_steps)), 1) if succ_steps else None,
        "mean_hurt": round(float(np.mean([r["hurt"] for r in valid])), 3) if valid else 0.0,
        "records": valid,
    }


def evaluate_enemy_type_sensitivity(
    policy: CombatPolicy,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Counterfactual check: hold room, position, velocity, size identical and swap ONLY
    (entity_type, variant, height, sprite_frame) across distinct enemies/bosses to measure
    how strongly the policy differentiates its action distribution."""
    dev = torch.device(device)
    policy = policy.to(dev).eval()

    gw, gh = 15, 9
    canvas = np.zeros((V3.CANVAS_H, V3.CANVAS_W, V3.ROOM_WORDS), dtype=np.float32)
    canvas[1 : gh - 1, 1 : gw - 1, 0] = 1.0
    P = np.zeros((1, V3.PF), dtype=np.float32)
    P[0, V3.col(V3.P_COLS, "x")] = 240.0
    P[0, V3.col(V3.P_COLS, "y")] = 180.0
    P[0, V3.col(V3.P_COLS, "hearts")] = 6.0
    P[0, V3.col(V3.P_COLS, "max_hearts")] = 6.0
    P[0, V3.col(V3.P_COLS, "grid_w")] = gw
    P[0, V3.col(V3.P_COLS, "grid_h")] = gh
    P[0, V3.col(V3.P_COLS, "controls")] = 1.0

    probes = [
        ("Gaper", 10, 0, 0.0, 0),
        ("Horf", 12, 0, 0.0, 0),
        ("BoomFly", 25, 0, 0.0, 0),
        ("RedBoomFly", 25, 1, 0.0, 0),
        ("LarryJr", 19, 0, 0.0, 0),
        ("TheHollow", 19, 1, 0.0, 0),
        ("Monstro_ground", 20, 0, 0.0, 0),
        ("Monstro_air", 20, 0, -120.0, 8),
        ("Wrath", 48, 0, 0.0, 0),
        ("SuperWrath", 48, 1, 0.0, 0),
    ]

    move_probs: dict[str, torch.Tensor] = {}
    shoot_probs: dict[str, torch.Tensor] = {}
    greedy_actions: dict[str, tuple[int, int]] = {}

    with torch.no_grad():
        for name, etype, evar, hgt, sf in probes:
            E = np.zeros((1, V3.EF), dtype=np.float32)
            E[0, V3.col(V3.E_COLS, "type")] = etype
            E[0, V3.col(V3.E_COLS, "variant")] = evar
            E[0, V3.col(V3.E_COLS, "x")] = 360.0
            E[0, V3.col(V3.E_COLS, "y")] = 180.0
            E[0, V3.col(V3.E_COLS, "size")] = 16.0
            E[0, V3.col(V3.E_COLS, "cdmg")] = 1.0
            E[0, V3.col(V3.E_COLS, "kind")] = V3.ENTITY_KIND["npc"]
            E[0, V3.col(V3.E_COLS, "npc_flags")] = 1 | 2 | 8
            E[0, V3.col(V3.E_COLS, "height")] = hgt
            E[0, V3.col(V3.E_COLS, "sprite_frame")] = sf
            enc = encode_v3_dict({"P": P, "canvas": canvas, "E": E})
            obs_t = {
                "player": torch.as_tensor(enc.player, dtype=torch.float32, device=dev).unsqueeze(0),
                "canvas": torch.as_tensor(enc.canvas, dtype=torch.float32, device=dev).unsqueeze(0),
                "entities": torch.as_tensor(enc.entities, dtype=torch.float32, device=dev).unsqueeze(0),
                "entity_type": torch.as_tensor(enc.entity_type, dtype=torch.long, device=dev).unsqueeze(0),
                "entity_variant": torch.as_tensor(enc.entity_variant, dtype=torch.long, device=dev).unsqueeze(0),
                "entity_kind": torch.as_tensor(enc.entity_kind, dtype=torch.long, device=dev).unsqueeze(0),
                "entity_anim": torch.as_tensor(enc.entity_anim, dtype=torch.long, device=dev).unsqueeze(0),
                "entity_mask": torch.as_tensor(enc.entity_mask, dtype=torch.bool, device=dev).unsqueeze(0),
                "prev_action": torch.as_tensor(enc.prev_action, dtype=torch.float32, device=dev).unsqueeze(0),
                "goal": torch.as_tensor(enc.goal, dtype=torch.float32, device=dev).unsqueeze(0),
            }
            ml, sl, _, _, _ = policy.forward_step(obs_t, policy.init_hidden(1, dev))
            move_probs[name] = F.softmax(ml[0], dim=-1).cpu()
            shoot_probs[name] = F.softmax(sl[0], dim=-1).cpu()
            greedy_actions[name] = (int(ml[0].argmax().item()), int(sl[0].argmax().item()))

    def _tv(p: torch.Tensor, q: torch.Tensor) -> float:
        return round(float(0.5 * (p - q).abs().sum().item()), 4)

    pairs = [
        ("Gaper", "Horf"),
        ("BoomFly", "RedBoomFly"),
        ("LarryJr", "TheHollow"),
        ("Monstro_ground", "Monstro_air"),
        ("Wrath", "SuperWrath"),
    ]
    pair_tv = {
        f"{a}_vs_{b}": {
            "move_tv": _tv(move_probs[a], move_probs[b]),
            "shoot_tv": _tv(shoot_probs[a], shoot_probs[b]),
        }
        for a, b in pairs
    }
    return {
        "greedy_actions": {k: list(v) for k, v in greedy_actions.items()},
        "pair_total_variation": pair_tv,
    }


def evaluate_obstacle_and_fire_probes(
    policy: CombatPolicy,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Counterfactual diagnostics matching real-machine failure probes:
      1. rock_wall_3cell: 3-cell rock wall between player and enemy (should detour & reduce rock-shooting)
      2. pit_3cell: 3-cell pit between player and enemy (does NOT block tears; ortho lane stays clear)
      3. adjacent_fire_type33: REAL AB+ lit fireplace (type=33, cdmg=1.0, kind=npc, npc_flags=1) 1 cell right
      4. single_rock_1cell: single isolated rock between player and enemy (speedrun/steady decisive routing)
      5. diagonal_off_axis: off-axis Gaper (dx=+140, dy=+100) testing axis alignment & selective shooting
      6. gaper_range_engagement: single Gaper at 180px & 320px (>260px tear range) in steady vs speedrun
      7. crowded_6_enemies_kiting: 6 Gapers in a 1x2 large room testing corner-retreat vs circular kiting
    """
    dev = torch.device(device)
    policy = policy.to(dev).eval()

    gw, gh = 15, 9

    def _base_frame(px_c: int, py_r: int, *, room_w: int = gw, room_h: int = gh) -> tuple[np.ndarray, np.ndarray]:
        canvas = np.zeros((V3.CANVAS_H, V3.CANVAS_W, V3.ROOM_WORDS), dtype=np.float32)
        canvas[1 : room_h - 1, 1 : room_w - 1, 0] = 1.0  # inside=1
        P = np.zeros((1, V3.PF), dtype=np.float32)
        px, py = cell_center(px_c, py_r)
        P[0, V3.col(V3.P_COLS, "x")] = px
        P[0, V3.col(V3.P_COLS, "y")] = py
        P[0, V3.col(V3.P_COLS, "hearts")] = 6.0
        P[0, V3.col(V3.P_COLS, "max_hearts")] = 6.0
        P[0, V3.col(V3.P_COLS, "damage")] = 3.5
        P[0, V3.col(V3.P_COLS, "max_fire_delay")] = 10.0
        P[0, V3.col(V3.P_COLS, "shot_speed")] = 1.0
        P[0, V3.col(V3.P_COLS, "range")] = 260.0
        P[0, V3.col(V3.P_COLS, "move_speed")] = 1.0
        P[0, V3.col(V3.P_COLS, "grid_w")] = room_w
        P[0, V3.col(V3.P_COLS, "grid_h")] = room_h
        P[0, V3.col(V3.P_COLS, "controls")] = 1.0
        return P, canvas

    def _make_gapers(coords: Sequence[tuple[float, float]]) -> np.ndarray:
        E = np.zeros((len(coords), V3.EF), dtype=np.float32)
        for i, (ex, ey) in enumerate(coords):
            E[i, V3.col(V3.E_COLS, "type")] = 10
            E[i, V3.col(V3.E_COLS, "x")] = ex
            E[i, V3.col(V3.E_COLS, "y")] = ey
            E[i, V3.col(V3.E_COLS, "size")] = 13.0
            E[i, V3.col(V3.E_COLS, "cdmg")] = 1.0
            E[i, V3.col(V3.E_COLS, "kind")] = V3.ENTITY_KIND["npc"]
            E[i, V3.col(V3.E_COLS, "npc_flags")] = 1 | 2 | 8
        return E

    def _run_probe(
        P: np.ndarray,
        canvas: np.ndarray,
        E: np.ndarray,
        *,
        style: CombatStyle = CombatStyle.STEADY,
    ) -> tuple[torch.Tensor, torch.Tensor, Any]:
        goal = GoalIntent(kind=GoalKind.CLEAR, style=style)
        enc = encode_v3_dict({"P": P, "canvas": canvas, "E": E}, goal=goal, style=style)
        obs_t = {
            "player": torch.as_tensor(enc.player, dtype=torch.float32, device=dev).unsqueeze(0),
            "canvas": torch.as_tensor(enc.canvas, dtype=torch.float32, device=dev).unsqueeze(0),
            "entities": torch.as_tensor(enc.entities, dtype=torch.float32, device=dev).unsqueeze(0),
            "entity_type": torch.as_tensor(enc.entity_type, dtype=torch.long, device=dev).unsqueeze(0),
            "entity_variant": torch.as_tensor(enc.entity_variant, dtype=torch.long, device=dev).unsqueeze(0),
            "entity_kind": torch.as_tensor(enc.entity_kind, dtype=torch.long, device=dev).unsqueeze(0),
            "entity_anim": torch.as_tensor(enc.entity_anim, dtype=torch.long, device=dev).unsqueeze(0),
            "entity_mask": torch.as_tensor(enc.entity_mask, dtype=torch.bool, device=dev).unsqueeze(0),
            "prev_action": torch.as_tensor(enc.prev_action, dtype=torch.float32, device=dev).unsqueeze(0),
            "goal": torch.as_tensor(enc.goal, dtype=torch.float32, device=dev).unsqueeze(0),
        }
        with torch.no_grad():
            ml, sl, _, _, _ = policy.forward_step(obs_t, policy.init_hidden(1, dev))
        return F.softmax(ml[0], dim=-1).cpu(), F.softmax(sl[0], dim=-1).cpu(), enc

    def _tv(p: torch.Tensor, q: torch.Tensor) -> float:
        return round(float(0.5 * (p - q).abs().sum().item()), 4)

    # Probe 1, 2 & 4: Player at (5, 4), Gaper at (9, 4); compare open vs 3-cell rock vs 1-cell rock vs 3-cell pit
    P_obs, c_open = _base_frame(5, 4)
    E_gaper = _make_gapers([cell_center(9, 4)])

    c_rock = c_open.copy()
    for r in (3, 4, 5):
        c_rock[r, 7, 0] = float(1 | (2 << 1) | (1 << 4))  # inside + solid rock
    c_rock1 = c_open.copy()
    c_rock1[4, 7, 0] = float(1 | (2 << 1) | (1 << 4))     # single isolated rock at (7, 4)
    c_pit = c_open.copy()
    for r in (3, 4, 5):
        c_pit[r, 7, 0] = float(1 | (1 << 5))  # inside + pit (does not block tears)

    m_open, s_open, enc_open = _run_probe(P_obs, c_open, E_gaper, style=CombatStyle.STEADY)
    m_rock, s_rock, enc_rock = _run_probe(P_obs, c_rock, E_gaper, style=CombatStyle.STEADY)
    m_pit, s_pit, enc_pit = _run_probe(P_obs, c_pit, E_gaper, style=CombatStyle.STEADY)

    m_open_spd, s_open_spd, _ = _run_probe(P_obs, c_open, E_gaper, style=CombatStyle.SPEEDRUN)
    m_rock1_spd, s_rock1_spd, enc_rock1 = _run_probe(P_obs, c_rock1, E_gaper, style=CombatStyle.SPEEDRUN)
    m_rock1_std, s_rock1_std, _ = _run_probe(P_obs, c_rock1, E_gaper, style=CombatStyle.STEADY)

    # Probe 3: Player at (6, 4), compare open vs REAL AB+ lit fireplace (type=33, cdmg=1.0, npc_flags=1) at (7, 4)
    P_fire, c_empty = _base_frame(6, 4)
    E_none = np.zeros((0, V3.EF), dtype=np.float32)
    E_fire = np.zeros((1, V3.EF), dtype=np.float32)
    fx, fy = cell_center(7, 4)
    E_fire[0, V3.col(V3.E_COLS, "type")] = 33
    E_fire[0, V3.col(V3.E_COLS, "x")] = fx
    E_fire[0, V3.col(V3.E_COLS, "y")] = fy
    E_fire[0, V3.col(V3.E_COLS, "size")] = 16.0
    E_fire[0, V3.col(V3.E_COLS, "cdmg")] = 1.0
    E_fire[0, V3.col(V3.E_COLS, "kind")] = V3.ENTITY_KIND["npc"]
    E_fire[0, V3.col(V3.E_COLS, "npc_flags")] = 1  # real AB+ engine IsEnemy=true signature!

    m_nofire, s_nofire, _ = _run_probe(P_fire, c_empty, E_none)
    m_fire, s_fire, enc_fire = _run_probe(P_fire, c_empty, E_fire)

    # Probe 5: Diagonal off-axis Gaper (dx=+140, dy=+100) -> no cardinal lane hits
    P_diag, c_diag = _base_frame(4, 3)
    px_d, py_d = float(P_diag[0, V3.col(V3.P_COLS, "x")]), float(P_diag[0, V3.col(V3.P_COLS, "y")])
    E_diag = _make_gapers([(px_d + 140.0, py_d + 100.0)])
    m_diag_std, s_diag_std, enc_diag = _run_probe(P_diag, c_diag, E_diag, style=CombatStyle.STEADY)
    m_diag_spd, s_diag_spd, _ = _run_probe(P_diag, c_diag, E_diag, style=CombatStyle.SPEEDRUN)

    # Probe 6: Single Gaper engagement at 180px (in-range) and 320px (>260px range) in steady vs speedrun
    P_rng, c_rng = _base_frame(3, 4)
    px_r, py_r = float(P_rng[0, V3.col(V3.P_COLS, "x")]), float(P_rng[0, V3.col(V3.P_COLS, "y")])
    E_180 = _make_gapers([(px_r + 180.0, py_r)])
    E_320 = _make_gapers([(px_r + 320.0, py_r)])
    m_180_std, s_180_std, _ = _run_probe(P_rng, c_rng, E_180, style=CombatStyle.STEADY)
    m_180_spd, s_180_spd, _ = _run_probe(P_rng, c_rng, E_180, style=CombatStyle.SPEEDRUN)
    m_320_std, s_320_std, enc_320 = _run_probe(P_rng, c_rng, E_320, style=CombatStyle.STEADY)
    m_320_spd, s_320_spd, _ = _run_probe(P_rng, c_rng, E_320, style=CombatStyle.SPEEDRUN)

    # Probe 7: Crowded 6-enemy 1x2 large room (player at (5, 7) near left wall, 6 Gapers pushing from right)
    P_cr, c_cr = _base_frame(5, 7, room_w=15, room_h=16)
    E_cr = _make_gapers([
        cell_center(8, 6), cell_center(9, 7), cell_center(8, 8),
        cell_center(10, 5), cell_center(10, 9), cell_center(11, 7),
    ])
    m_cr_std, _, _ = _run_probe(P_cr, c_cr, E_cr, style=CombatStyle.STEADY)
    m_cr_spd, _, _ = _run_probe(P_cr, c_cr, E_cr, style=CombatStyle.SPEEDRUN)

    def _prob_sum(dist: torch.Tensor, idxs: Sequence[int]) -> float:
        return round(float(sum(dist[i].item() for i in idxs)), 4)

    return {
        "rock_wall_3cell": {
            "move_tv": _tv(m_open, m_rock),
            "shoot_tv": _tv(s_open, s_rock),
            "open_los_clear": float(enc_open.entities[0, 28]),
            "rock_los_clear": float(enc_rock.entities[0, 28]),
            "open_ortho_hit_right": float(enc_open.player[25]),
            "rock_ortho_hit_right": float(enc_rock.player[25]),
            "open_aim_label": int(enc_open.aim_label),
            "rock_aim_label": int(enc_rock.aim_label),
            "open_shoot_right_prob": round(float(s_open[2].item()), 4),
            "rock_shoot_right_prob": round(float(s_rock[2].item()), 4),
            "rock_noshoot_prob": round(float(s_rock[0].item()), 4),
            "open_greedy": [int(m_open.argmax().item()), int(s_open.argmax().item())],
            "rock_greedy": [int(m_rock.argmax().item()), int(s_rock.argmax().item())],
        },
        "single_rock_1cell": {
            "speedrun_move_tv": _tv(m_open_spd, m_rock1_spd),
            "speedrun_shoot_tv": _tv(s_open_spd, s_rock1_spd),
            "ortho_hit_right": float(enc_rock1.player[25]),
            "aim_label": int(enc_rock1.aim_label),
            "speedrun_stay_prob": round(float(m_rock1_spd[0].item()), 4),
            "speedrun_shoot_right_prob": round(float(s_rock1_spd[2].item()), 4),
            "speedrun_noshoot_prob": round(float(s_rock1_spd[0].item()), 4),
            "speedrun_greedy": [int(m_rock1_spd.argmax().item()), int(s_rock1_spd.argmax().item())],
            "steady_stay_prob": round(float(m_rock1_std[0].item()), 4),
            "steady_shoot_right_prob": round(float(s_rock1_std[2].item()), 4),
            "steady_noshoot_prob": round(float(s_rock1_std[0].item()), 4),
            "steady_greedy": [int(m_rock1_std.argmax().item()), int(s_rock1_std.argmax().item())],
        },
        "pit_3cell": {
            "move_tv": _tv(m_open, m_pit),
            "shoot_tv": _tv(s_open, s_pit),
            "pit_los_clear": float(enc_pit.entities[0, 28]),
            "pit_ortho_hit_right": float(enc_pit.player[25]),
            "pit_aim_label": int(enc_pit.aim_label),
            "pit_shoot_right_prob": round(float(s_pit[2].item()), 4),
        },
        "adjacent_fire_type33": {
            "move_tv": _tv(m_nofire, m_fire),
            "shoot_tv": _tv(s_nofire, s_fire),
            "fire_env_hazard_flag": float(enc_fire.entities[0, 29]),
            "fire_is_enemy_flag": float(enc_fire.entities[0, 12]),
            "fire_canvas_hazard": float(enc_fire.canvas[4, 4, 7]),
            "fire_canvas_enemy": float(enc_fire.canvas[10, 4, 7]),
            "nofire_greedy": [int(m_nofire.argmax().item()), int(s_nofire.argmax().item())],
            "fire_greedy": [int(m_fire.argmax().item()), int(s_fire.argmax().item())],
        },
        "diagonal_off_axis": {
            "ortho_hit_any": float(enc_diag.player[24:28].max()),
            "aim_label": int(enc_diag.aim_label),
            "steady_noshoot_prob": round(float(s_diag_std[0].item()), 4),
            "steady_retreat_left_prob": _prob_sum(m_diag_std, (6, 7, 8)),
            "steady_align_prob": _prob_sum(m_diag_std, (3, 4, 5)),
            "steady_greedy": [int(m_diag_std.argmax().item()), int(s_diag_std.argmax().item())],
            "speedrun_noshoot_prob": round(float(s_diag_spd[0].item()), 4),
            "speedrun_align_prob": _prob_sum(m_diag_spd, (3, 4, 5)),
            "speedrun_greedy": [int(m_diag_spd.argmax().item()), int(s_diag_spd.argmax().item())],
        },
        "gaper_range_engagement": {
            "dist_180_speedrun": {
                "approach_right_prob": _prob_sum(m_180_spd, (2, 3, 4)),
                "retreat_left_prob": _prob_sum(m_180_spd, (6, 7, 8)),
                "stay_prob": round(float(m_180_spd[0].item()), 4),
                "shoot_right_prob": round(float(s_180_spd[2].item()), 4),
                "greedy": [int(m_180_spd.argmax().item()), int(s_180_spd.argmax().item())],
            },
            "dist_180_steady": {
                "approach_right_prob": _prob_sum(m_180_std, (2, 3, 4)),
                "retreat_left_prob": _prob_sum(m_180_std, (6, 7, 8)),
                "stay_prob": round(float(m_180_std[0].item()), 4),
                "shoot_right_prob": round(float(s_180_std[2].item()), 4),
                "greedy": [int(m_180_std.argmax().item()), int(s_180_std.argmax().item())],
            },
            "dist_320_speedrun": {
                "ortho_hit_right": float(enc_320.player[25]),
                "approach_right_prob": _prob_sum(m_320_spd, (2, 3, 4)),
                "retreat_left_prob": _prob_sum(m_320_spd, (6, 7, 8)),
                "stay_prob": round(float(m_320_spd[0].item()), 4),
                "noshoot_prob": round(float(s_320_spd[0].item()), 4),
                "greedy": [int(m_320_spd.argmax().item()), int(s_320_spd.argmax().item())],
            },
            "dist_320_steady": {
                "approach_right_prob": _prob_sum(m_320_std, (2, 3, 4)),
                "retreat_left_prob": _prob_sum(m_320_std, (6, 7, 8)),
                "stay_prob": round(float(m_320_std[0].item()), 4),
                "noshoot_prob": round(float(s_320_std[0].item()), 4),
                "greedy": [int(m_320_std.argmax().item()), int(s_320_std.argmax().item())],
            },
        },
        "crowded_6_enemies_kiting": {
            "steady_retreat_left_prob": _prob_sum(m_cr_std, (6, 7, 8)),
            "steady_tangential_prob": _prob_sum(m_cr_std, (1, 2, 4, 5)),
            "steady_greedy_move": int(m_cr_std.argmax().item()),
            "speedrun_retreat_left_prob": _prob_sum(m_cr_spd, (6, 7, 8)),
            "speedrun_tangential_prob": _prob_sum(m_cr_spd, (1, 2, 4, 5)),
            "speedrun_greedy_move": int(m_cr_spd.argmax().item()),
        },
    }


def evaluate_floor_survival(
    *,
    ckpt_path: str | Path,
    game_seeds: Sequence[int] = (101, 102, 103, 104, 105, 106),
    style: CombatStyle = CombatStyle.STEADY,
    max_steps: int = 1600,
    port: int = 28920,
    device: str = "cuda",
    deterministic: bool = True,
) -> dict[str, Any]:
    """Multi-room no-heal floor survival evaluation using M1 Arbiter + ScriptedMacro + RLCombatPolicy.

    Measures true continuous floor progression (3 red hearts carried across rooms without resets):
      - mean_rooms_cleared, mean_rooms_visited, survival_rate, mean_hurt_per_cleared_room,
        boss_reached_rate, boss_cleared_rate.
    """
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    rl_combat = RLCombatPolicy.from_checkpoint(ckpt_path, device=dev, deterministic=deterministic)
    rl_combat.default_style = style

    records: list[dict[str, Any]] = []
    with closing(launch(f"m3flr_{style.value}", port)) as root, gym.make(
        ENV_ID, instance=root, task="floor", horizon=max_steps + 32
    ) as env:
        for seed in game_seeds:
            arbiter = Arbiter(ArbiterConfig(combat_stall_timeout_frames=360))
            macro = ScriptedMacroPolicy(door_timeout_frames=280)
            obs, info = env.reset(options={"game_seed": int(seed)})
            snap = decode_obs(obs)
            arbiter.reset(snap, frame=int(info["frames"]))
            arbiter.submit_intent(MaskIntent(bomb=False, item=False, pill=False, drop=False), frame=0)
            macro.reset()
            rl_combat.reset()

            visited_rooms: list[tuple[int, ...]] = [snap.room_id] if snap.room_id else []
            cleared_rooms: list[tuple[int, ...]] = []
            prev_hp = _player_hp(snap)
            total_hurt = 0.0
            boss_reached = False
            boss_cleared = False
            escalations = 0
            dead = False
            steps_taken = 0

            for _ in range(max_steps):
                steps_taken += 1
                frame = int(info["frames"])
                if snap.player is not None and snap.player.room_type == 5:
                    boss_reached = True
                if arbiter.needs_macro_decision(snap) is not None:
                    for intent in macro.plan_intents(snap, arbiter.active_goal, arbiter.escalate_reason):
                        arbiter.submit_intent(intent, frame=frame)

                rl_combat.bind_obs(obs)
                prev_mode = arbiter.mode
                decision = arbiter.step(snap, frame=frame, combat_fn=rl_combat.act, macro_fn=macro.act)
                if prev_mode != ArbiterMode.ESCALATE and decision.mode == ArbiterMode.ESCALATE:
                    escalations += 1

                for ev in decision.events:
                    if ev.kind == "room_cleared" and snap.room_id and snap.room_id not in cleared_rooms:
                        cleared_rooms.append(snap.room_id)
                        if snap.player is not None and snap.player.room_type == 5:
                            boss_cleared = True

                obs, _, term, trunc, info = env.step(decision.action_code)
                snap = decode_obs(obs)
                if snap.room_id and snap.room_id not in visited_rooms:
                    visited_rooms.append(snap.room_id)
                cur_hp = _player_hp(snap)
                total_hurt += max(0.0, prev_hp - cur_hp)
                prev_hp = cur_hp

                dead = bool(info.get("death", False)) or snap.dead
                if dead or term or trunc or boss_cleared:
                    break

            records.append(
                {
                    "seed": int(seed),
                    "rooms_visited": len(visited_rooms),
                    "rooms_cleared": len(cleared_rooms),
                    "dead": bool(dead),
                    "steps": int(steps_taken),
                    "total_hurt": round(float(total_hurt), 2),
                    "boss_reached": bool(boss_reached),
                    "boss_cleared": bool(boss_cleared),
                    "escalations": int(escalations),
                }
            )

    n = len(records)
    total_cleared = sum(r["rooms_cleared"] for r in records)
    total_hurt_all = sum(r["total_hurt"] for r in records)
    return {
        "style": style.value,
        "episodes": n,
        "mean_rooms_cleared": round(float(np.mean([r["rooms_cleared"] for r in records])), 2) if n else 0.0,
        "mean_rooms_visited": round(float(np.mean([r["rooms_visited"] for r in records])), 2) if n else 0.0,
        "survival_rate": round(float(np.mean([0.0 if r["dead"] else 1.0 for r in records])), 4) if n else 0.0,
        "boss_reached_rate": round(float(np.mean([1.0 if r["boss_reached"] else 0.0 for r in records])), 4) if n else 0.0,
        "boss_cleared_rate": round(float(np.mean([1.0 if r["boss_cleared"] else 0.0 for r in records])), 4) if n else 0.0,
        "mean_hurt_per_cleared_room": round(total_hurt_all / max(1, total_cleared), 3),
        "mean_escalations": round(float(np.mean([r["escalations"] for r in records])), 2) if n else 0.0,
        "records": records,
    }


def evaluate_arbiter_m3_intervention(
    *,
    ckpt_path: str | Path,
    out_dir: str | Path,
    game_seed: int = 57,
    max_steps: int = 520,
    port: int = 28860,
    device: str = "cuda",
    deterministic: bool = True,
) -> dict[str, Any]:
    """End-to-end M3 Arbiter floor demo:
    - Macro handles room-to-room door transitions; M3 RLCombatPolicy handles combat CLEAR +
      mid-combat GOTO_CELL intervention.
    - Saves ABPS + JSONL bundle and verifies deterministic replay in a fresh AB+ process.
    """
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    rl_combat = RLCombatPolicy.from_checkpoint(ckpt_path, device=dev, deterministic=deterministic)
    arbiter = Arbiter(ArbiterConfig(combat_stall_timeout_frames=360))
    macro = ScriptedMacroPolicy(door_timeout_frames=280)
    log = EventLog()

    visited_rooms: list[tuple[int, ...]] = []
    cleared_rooms: list[tuple[int, ...]] = []
    injected_combat_goal = False
    combat_goal_completed = False
    combat_steps_in_room = 0
    post_clear_entered_next = False
    last_cleared: tuple[int, ...] | None = None
    rng = np.random.default_rng(game_seed + 77)

    bdir = Path(out_dir).resolve()
    with closing(launch("m3arb", port)) as root, gym.make(
        ENV_ID, instance=root, task="floor", horizon=max(max_steps + 64, 560)
    ) as env:
        obs, info = env.reset(options={"game_seed": game_seed})
        snap = decode_obs(obs)
        arbiter.reset(snap, frame=int(info["frames"]))
        arbiter.submit_intent(MaskIntent(bomb=False, item=False, pill=False, drop=False), frame=0)
        macro.reset()
        rl_combat.reset()
        if snap.room_id:
            visited_rooms.append(snap.room_id)
        ended_done = False

        for _ in range(max_steps):
            frame = int(info["frames"])
            if arbiter.needs_macro_decision(snap) is not None:
                for intent in macro.plan_intents(snap, arbiter.active_goal, arbiter.escalate_reason):
                    arbiter.submit_intent(intent, frame=frame)

            if (
                not injected_combat_goal
                and arbiter.mode == ArbiterMode.COMBAT
                and snap.in_combat
                and arbiter.active_goal is None
            ):
                combat_steps_in_room += 1
                if combat_steps_in_room == 8:
                    target = _pick_distant_cell(snap, rng, min_dist_cells=4, max_dist_cells=8)
                    if target is not None:
                        arbiter.submit_intent(
                            GoalIntent(kind=GoalKind.GOTO_CELL, target=target, timeout_frames=240, id="m3_mid_detour"),
                            frame=frame,
                        )
                        injected_combat_goal = True

            rl_combat.bind_obs(obs)
            decision = arbiter.step(snap, frame=frame, combat_fn=rl_combat.act, macro_fn=macro.act)
            log.append(decision, snap)
            assert decision.heads[2:] == (0, 0, 0, 0), f"utility head leaked: {decision.heads}"

            for ev in decision.events:
                if ev.kind == "goal_completed" and ev.data.get("goal", {}).get("id") == "m3_mid_detour":
                    combat_goal_completed = True
                if ev.kind == "room_cleared" and snap.room_id not in cleared_rooms:
                    cleared_rooms.append(snap.room_id)
                    last_cleared = snap.room_id
                if ev.kind == "room_changed" and last_cleared is not None and snap.room_id != last_cleared:
                    post_clear_entered_next = True
            if snap.room_id and snap.room_id not in visited_rooms:
                visited_rooms.append(snap.room_id)

            obs, _, term, trunc, info = env.step(decision.action_code)
            snap = decode_obs(obs)
            ended_done = bool(term or trunc)
            if ended_done:
                break
            if (
                len(visited_rooms) >= 3
                and len(cleared_rooms) >= 1
                and post_clear_entered_next
                and injected_combat_goal
            ):
                break

        if not ended_done:
            save_episode_bundle(bdir, env=env, log=log, game_seed=game_seed, metadata={"ckpt": str(ckpt_path), "milestone": "M3"})

    if not ended_done:
        with closing(launch("m3arbv", port + 10)) as fresh_root:
            replay = verify_episode_bundle(bdir, instance=fresh_root, task="floor")
    else:
        replay = {"verified": False, "reason": "episode_terminated_before_save"}

    return {
        "game_seed": game_seed,
        "steps": len(log.records),
        "visited_rooms": [list(r) for r in visited_rooms],
        "cleared_rooms": [list(r) for r in cleared_rooms],
        "injected_combat_goal": injected_combat_goal,
        "combat_goal_completed": combat_goal_completed,
        "post_clear_entered_next": post_clear_entered_next,
        "mode_transitions": [{"step": s, "from": f, "to": t} for s, f, t in log.mode_transitions()],
        "replay": replay,
    }
