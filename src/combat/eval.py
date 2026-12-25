"""Reproducible paired holdout evaluation and M1 Arbiter integration check for M2."""
from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import gymnasium as gym
import numpy as np
import torch

from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.isaac_gym import ENV_ID
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import action_code

from arbiter import (
    Arbiter,
    ArbiterConfig,
    ArbiterMode,
    EventLog,
    MaskIntent,
    decode_obs,
    save_episode_bundle,
    verify_episode_bundle,
)
from arbiter.stubs import HeuristicCombatPolicy, ScriptedMacroPolicy

from .anchors import AnchorPool, RoomAnchor
from .obs_encoder import encode_batch_obs
from .policy import CombatPolicy
from .policy_adapter import RLCombatPolicy


def _summarize_episodes(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"episodes": 0}
    clears = [1.0 if r["success"] else 0.0 for r in records]
    deaths = [1.0 if r["death"] else 0.0 for r in records]
    timeouts = [1.0 if r["timeout"] else 0.0 for r in records]
    rets = [float(r["return"]) for r in records]
    hurts = [float(r["hurt"]) for r in records]
    steps = [int(r["steps"]) for r in records]
    clear_steps = [int(r["steps"]) for r in records if r["success"]]

    by_tier: dict[str, dict[str, Any]] = {}
    for tier in sorted({r["tier"] for r in records}):
        sub = [r for r in records if r["tier"] == tier]
        by_tier[tier] = {
            "episodes": len(sub),
            "clear_rate": round(float(np.mean([1.0 if x["success"] else 0.0 for x in sub])), 4),
            "mean_hurt": round(float(np.mean([float(x["hurt"]) for x in sub])), 3),
            "mean_return": round(float(np.mean([float(x["return"]) for x in sub])), 4),
            "mean_steps": round(float(np.mean([int(x["steps"]) for x in sub])), 1),
        }

    return {
        "episodes": len(records),
        "clear_rate": round(float(np.mean(clears)), 4),
        "death_rate": round(float(np.mean(deaths)), 4),
        "timeout_rate": round(float(np.mean(timeouts)), 4),
        "mean_return": round(float(np.mean(rets)), 4),
        "mean_hurt": round(float(np.mean(hurts)), 3),
        "mean_steps": round(float(np.mean(steps)), 1),
        "clear_steps_mean": round(float(np.mean(clear_steps)), 1) if clear_steps else None,
        "by_tier": by_tier,
    }


def evaluate_policy_on_pool(
    *,
    pool: AnchorPool,
    mode: str,  # "rl_greedy" | "rl_sample" | "heuristic" | "random"
    policy: CombatPolicy | None = None,
    device: str | torch.device = "cpu",
    num_workers: int = 4,
    horizon: int = 240,
    port: int = 28700,
    seed: int = 123,
) -> dict[str, Any]:
    """Evaluate one policy across every anchor in `pool` using parallel IsaacBatch(task='room')."""
    if len(pool) == 0:
        raise ValueError("eval pool is empty")
    dev = torch.device(device)
    if mode.startswith("rl"):
        if policy is None:
            raise ValueError("RL mode requires a CombatPolicy")
        policy = policy.to(dev)
        policy.eval()

    rng = np.random.default_rng(seed)
    anchors = list(pool.anchors)
    n_workers = max(1, min(int(num_workers), len(anchors)))
    records: list[dict[str, Any]] = []

    with IsaacBatch(n_workers, port=port, task="room", horizon=horizon, profile=None, copy=False) as vec:
        for batch_start in range(0, len(anchors), n_workers):
            batch_anchors = anchors[batch_start : batch_start + n_workers]
            active_n = len(batch_anchors)
            # Pad trailing batch slots with anchor 0 so IsaacBatch receives n_workers starts
            padded: list[RoomAnchor] = batch_anchors + [batch_anchors[0]] * (n_workers - active_n)
            starts = [{"state": pool.get_bytes(a), "park": False} for a in padded]
            vec_obs, _ = vec.reset(options={"starts": starts})

            prev_moves: list[int | None] = [None] * n_workers
            prev_shoots: list[int | None] = [None] * n_workers
            heuristics = [HeuristicCombatPolicy() for _ in range(n_workers)]
            hidden = policy.init_hidden(n_workers, dev) if policy is not None else None

            finished = np.zeros(n_workers, dtype=bool)
            finished[active_n:] = True  # ignore padded slots
            ep_ret = np.zeros(n_workers, dtype=np.float32)
            ep_steps = np.zeros(n_workers, dtype=np.int64)
            slot_results: dict[int, dict[str, Any]] = {}

            while not finished.all():
                if mode in ("rl_greedy", "rl_sample"):
                    assert policy is not None and hidden is not None
                    obs_np = encode_batch_obs(vec_obs, prev_moves, prev_shoots)
                    obs_t = {
                        "player": torch.as_tensor(obs_np["player"], dtype=torch.float32, device=dev),
                        "canvas": torch.as_tensor(obs_np["canvas"], dtype=torch.float32, device=dev),
                        "entities": torch.as_tensor(obs_np["entities"], dtype=torch.float32, device=dev),
                        "entity_type": torch.as_tensor(obs_np["entity_type"], dtype=torch.long, device=dev),
                        "entity_variant": torch.as_tensor(obs_np["entity_variant"], dtype=torch.long, device=dev),
                        "entity_kind": torch.as_tensor(obs_np["entity_kind"], dtype=torch.long, device=dev),
                        "entity_anim": torch.as_tensor(obs_np["entity_anim"], dtype=torch.long, device=dev),
                        "entity_mask": torch.as_tensor(obs_np["entity_mask"], dtype=torch.bool, device=dev),
                        "prev_action": torch.as_tensor(obs_np["prev_action"], dtype=torch.float32, device=dev),
                        "goal": torch.as_tensor(obs_np["goal"], dtype=torch.float32, device=dev),
                    }
                    m_t, s_t, _, _, hidden = policy.act(obs_t, hidden, deterministic=(mode == "rl_greedy"))
                    moves = m_t.cpu().numpy()
                    shoots = s_t.cpu().numpy()
                elif mode == "heuristic":
                    moves = np.zeros(n_workers, dtype=np.int64)
                    shoots = np.zeros(n_workers, dtype=np.int64)
                    for i in range(n_workers):
                        if finished[i]:
                            continue
                        snap = decode_obs({"frame": vec_obs["frame"][i], "length": int(vec_obs["length"][i])})
                        act = heuristics[i].act(snap, None)
                        moves[i], shoots[i] = act.move, act.shoot
                elif mode == "random":
                    moves = rng.integers(0, 9, size=n_workers, dtype=np.int64)
                    shoots = rng.integers(0, 5, size=n_workers, dtype=np.int64)
                else:
                    raise ValueError(f"unknown eval mode: {mode!r}")

                # Submit step ONLY for unfinished slots via streaming API so finished slots aren't stepped!
                live_ids = [i for i in range(n_workers) if not finished[i]]
                live_codes = [action_code(int(moves[i]), int(shoots[i]), 0, 0, 0, 0) for i in live_ids]
                vec.submit_step(live_ids, live_codes)
                ready = vec.receive(minimum=len(live_ids))
                vec_obs = vec.observations

                for i, reward, term, trunc, info in ready:
                    prev_moves[i] = int(moves[i])
                    prev_shoots[i] = int(shoots[i])
                    ep_ret[i] += float(reward)
                    ep_steps[i] += 1
                    if term or trunc:
                        finished[i] = True
                        anc = padded[i]
                        slot_results[i] = {
                            "anchor_id": anc.anchor_id,
                            "seed": anc.seed,
                            "tier": anc.tier,
                            "enemy_count": anc.enemy_count,
                            "success": bool(info["success"]),
                            "death": bool(info["death"]),
                            "timeout": bool(trunc and not term),
                            "left_room": bool(info.get("left_room", False)),
                            "hurt": float(info.get("hurt", 0.0)),
                            "return": round(float(ep_ret[i]), 4),
                            "steps": int(ep_steps[i]),
                        }

            for i in range(active_n):
                records.append(slot_results[i])

    return {
        "mode": mode,
        "summary": _summarize_episodes(records),
        "episodes": records,
    }


def evaluate_arbiter_floor_integration(
    *,
    ckpt_path: str | Path,
    out_dir: str | Path,
    game_seed: int = 57,
    max_steps: int = 500,
    port: int = 28760,
    device: str = "cuda",
    deterministic: bool = True,
) -> dict[str, Any]:
    """Plug the trained M2 RLCombatPolicy into M1 Arbiter on a real floor & verify replay."""
    dev = device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    rl_combat = RLCombatPolicy.from_checkpoint(ckpt_path, device=dev, deterministic=deterministic)
    arbiter = Arbiter(ArbiterConfig(combat_stall_timeout_frames=360))
    macro = ScriptedMacroPolicy(door_timeout_frames=240)
    log = EventLog()

    visited_rooms: list[tuple[int, ...]] = []
    cleared_rooms: list[tuple[int, ...]] = []
    post_clear_entered_next = False
    last_cleared: tuple[int, ...] | None = None

    bdir = Path(out_dir).resolve()
    with closing(launch("m2arb", port)) as root, gym.make(
        ENV_ID, instance=root, task="floor", horizon=max(max_steps + 64, 512)
    ) as env:
        obs, info = env.reset(options={"game_seed": game_seed})
        snap = decode_obs(obs)
        arbiter.reset(snap, frame=int(info["frames"]))
        arbiter.submit_intent(MaskIntent(bomb=False, item=False, pill=False, drop=False), frame=0)
        macro.reset()
        rl_combat.reset()
        if snap.room_id:
            visited_rooms.append(snap.room_id)

        for _ in range(max_steps):
            frame = int(info["frames"])
            if arbiter.needs_macro_decision(snap) is not None:
                for intent in macro.plan_intents(snap, arbiter.active_goal, arbiter.escalate_reason):
                    arbiter.submit_intent(intent, frame=frame)

            rl_combat.bind_obs(obs)
            decision = arbiter.step(snap, frame=frame, combat_fn=rl_combat.act, macro_fn=macro.act)
            log.append(decision, snap)
            assert decision.heads[2:] == (0, 0, 0, 0), f"utility head leaked: {decision.heads}"

            for ev in decision.events:
                if ev.kind == "room_cleared" and snap.room_id not in cleared_rooms:
                    cleared_rooms.append(snap.room_id)
                    last_cleared = snap.room_id
                if ev.kind == "room_changed" and last_cleared is not None and snap.room_id != last_cleared:
                    post_clear_entered_next = True
            if snap.room_id and snap.room_id not in visited_rooms:
                visited_rooms.append(snap.room_id)

            obs, _, term, trunc, info = env.step(decision.action_code)
            snap = decode_obs(obs)
            if term or trunc:
                break
            if len(visited_rooms) >= 3 and len(cleared_rooms) >= 1 and post_clear_entered_next:
                break

        save_episode_bundle(bdir, env=env, log=log, game_seed=game_seed, metadata={"ckpt": str(ckpt_path)})

    with closing(launch("m2arbv", port + 10)) as fresh_root:
        replay = verify_episode_bundle(bdir, instance=fresh_root, task="floor")

    return {
        "game_seed": game_seed,
        "steps": len(log.records),
        "visited_rooms": [list(r) for r in visited_rooms],
        "cleared_rooms": [list(r) for r in cleared_rooms],
        "post_clear_entered_next": post_clear_entered_next,
        "mode_transitions": [{"step": s, "from": f, "to": t} for s, f, t in log.mode_transitions()],
        "replay": replay,
    }
