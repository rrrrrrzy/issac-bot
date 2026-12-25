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
                    prev_moves[i] = int(moves[i])
                    prev_shoots[i] = int(shoots[i])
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
