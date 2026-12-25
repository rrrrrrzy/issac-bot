"""Unit tests for M2 PPO update mechanics, checkpointing, and RLCombatPolicy Arbiter adapter."""
from pathlib import Path

import numpy as np
import torch

from isaac_bridge import schema_v3 as V3

from arbiter import Arbiter, ArbiterConfig, ArbiterMode, MacroAction, decode_obs
from combat.anchors import AnchorPool, RoomAnchor, classify_tier
from combat.obs_encoder import (
    CANVAS_CHANNELS,
    CANVAS_H,
    CANVAS_W,
    ENTITY_NUM_DIM,
    GOAL_DIM,
    MAX_ENTITIES,
    PLAYER_DIM,
    PREV_ACTION_DIM,
)
from combat.policy import CombatPolicy, PolicyConfig
from combat.policy_adapter import RLCombatPolicy
from combat.ppo import PPOConfig, RolloutBuffer, load_policy_checkpoint, ppo_update, save_checkpoint


def test_rollout_buffer_gae_and_ppo_update_step(tmp_path: Path):
    torch.manual_seed(7)
    cfg = PPOConfig(
        num_envs=2,
        rollout_steps=8,
        chunk_len=4,
        hidden_dim=64,
        entity_dim=32,
        ppo_epochs=2,
        minibatch_chunks=2,
        aux_aim_coef=0.2,
        device="cpu",
    )
    policy = CombatPolicy(PolicyConfig(hidden_dim=64, entity_dim=32, use_gru=True))
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    buf = RolloutBuffer(cfg.rollout_steps, cfg.num_envs, cfg.hidden_dim)

    rng = np.random.default_rng(7)
    for step in range(cfg.rollout_steps):
        obs_b = {
            "player": rng.standard_normal((2, PLAYER_DIM)).astype(np.float32),
            "canvas": rng.standard_normal((2, CANVAS_CHANNELS, CANVAS_H, CANVAS_W)).astype(np.float32),
            "entities": rng.standard_normal((2, MAX_ENTITIES, ENTITY_NUM_DIM)).astype(np.float32),
            "entity_type": rng.integers(0, 16, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_variant": rng.integers(0, 8, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_kind": rng.integers(0, 8, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_anim": rng.integers(0, 32, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_mask": np.zeros((2, MAX_ENTITIES), dtype=bool),
            "prev_action": np.zeros((2, PREV_ACTION_DIM), dtype=np.float32),
            "goal": np.zeros((2, GOAL_DIM), dtype=np.float32),
            "aim_label": np.array([2, 4], dtype=np.int64),
        }
        obs_b["entity_mask"][:, :2] = True
        buf.add(
            obs_b,
            hidden_before=np.zeros((2, 64), dtype=np.float32),
            episode_start=np.array([1.0 if step in (0, 4) else 0.0, 1.0 if step == 0 else 0.0], dtype=np.float32),
            move=np.array([1, 3], dtype=np.int64),
            shoot=np.array([2, 4], dtype=np.int64),
            logp=np.array([-3.5, -3.5], dtype=np.float32),
            value=np.array([0.1, -0.1], dtype=np.float32),
            reward=np.array([0.2, -0.1], dtype=np.float32),
            step_done=np.array([1.0 if step == 3 else 0.0, 0.0], dtype=np.float32),
        )

    buf.compute_gae(last_values=np.array([0.0, 0.1], dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    assert np.isfinite(buf.advantages).all() and np.isfinite(buf.returns).all()

    stats = ppo_update(policy, opt, buf, cfg, torch.device("cpu"), ent_coef=0.01)
    assert all(np.isfinite(v) for v in stats.values())
    assert stats["entropy"] > 0.0

    ckpt = save_checkpoint(
        tmp_path / "test.pt",
        policy=policy,
        optimizer=opt,
        cfg=cfg,
        global_steps=16,
        update_idx=1,
        metrics=stats,
    )
    loaded, meta = load_policy_checkpoint(ckpt, device="cpu")
    assert meta["global_steps"] == 16
    for p1, p2 in zip(policy.parameters(), loaded.parameters()):
        torch.testing.assert_close(p1, p2)


def test_rl_combat_policy_adapter_integrates_with_m1_arbiter():
    policy = CombatPolicy(PolicyConfig(hidden_dim=64, entity_dim=32, use_gru=True))
    adapter = RLCombatPolicy(policy, device="cpu", deterministic=True)
    arb = Arbiter(ArbiterConfig())

    gw, gh = 15, 9
    canvas = np.zeros((V3.CANVAS_H, V3.CANVAS_W, V3.ROOM_WORDS), dtype=np.float32)
    canvas[1 : gh - 1, 1 : gw - 1, 0] = 1.0
    minimap = np.zeros((V3.MAP_SIDE * V3.MAP_SIDE,), dtype=np.float32)
    minimap[85] = float(1 | (1 << 1) | (0 << 2) | (1 << 3) | (1 << 4))  # shown, visited, not clear, current
    P = np.zeros((1, V3.PF), dtype=np.float32)
    P[0, V3.col(V3.P_COLS, "x")] = 240.0
    P[0, V3.col(V3.P_COLS, "y")] = 180.0
    P[0, V3.col(V3.P_COLS, "grid_w")] = gw
    P[0, V3.col(V3.P_COLS, "grid_h")] = gh
    P[0, V3.col(V3.P_COLS, "controls")] = 1.0
    E = np.zeros((1, V3.EF), dtype=np.float32)
    E[0, V3.col(V3.E_COLS, "x")] = 380.0
    E[0, V3.col(V3.E_COLS, "y")] = 180.0
    E[0, V3.col(V3.E_COLS, "kind")] = V3.ENTITY_KIND["npc"]
    E[0, V3.col(V3.E_COLS, "npc_flags")] = 1 | 2 | 8

    frame = {"canvas": canvas, "minimap": minimap, "P": P, "E": E}
    snap = decode_obs(frame)
    arb.reset(snap, frame=0)

    adapter.bind_obs(frame)
    dec = arb.step(snap, frame=4, combat_fn=adapter.act, macro_fn=lambda s, g, r: MacroAction())
    assert dec.mode == ArbiterMode.COMBAT
    assert 0 <= dec.heads[0] < 9 and 0 <= dec.heads[1] < 5
    assert dec.heads[2:] == (0, 0, 0, 0)  # v1 mask strictly respected


def test_anchor_pool_manifest_roundtrip_and_tier_filter(tmp_path: Path):
    t1 = tmp_path / "a.abps"
    t2 = tmp_path / "b.abps"
    t1.write_bytes(b"ABPS1")
    t2.write_bytes(b"ABPS2")
    pool = AnchorPool(
        [
            RoomAnchor("a", 100, (85,), 2, (10,), False, 15, 9, classify_tier(2, False), t1),
            RoomAnchor("b", 101, (86,), 5, (10, 12), False, 15, 9, classify_tier(5, False), t2),
        ]
    )
    m = pool.save_manifest(tmp_path / "anchors.json")
    loaded = AnchorPool.load_manifest(m)
    assert len(loaded) == 2
    assert len(loaded.filter_tiers(["easy"])) == 1
    assert loaded.get_bytes(loaded.anchors[0]) == b"ABPS1"
