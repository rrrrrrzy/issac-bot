"""M3 Goal-Conditioned GPU Recurrent Factored-Head PPO trainer.

Trains on real AB+ rooms (normal 1x1 & large, Boss, Miniboss, cleared obstacle rooms)
via RoomCatalog + GotoRoomSlot on `clear / goto_cell / hold` with mid-episode goal switches.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.isaac_gym import decode as decode_gym_obs
from isaac_bridge.schema_v3 import action_code

from arbiter.obs import RoomSnapshot, dead_snapshot, decode_v3_dict
from arbiter.protocol import CombatStyle, GoalIntent

from .goals import GoalEpisodeTracker, GoalRewardConfig
from .obs_encoder import (
    CANVAS_CHANNELS,
    CANVAS_H,
    CANVAS_W,
    ENTITY_NUM_DIM,
    GOAL_DIM,
    MAX_ENTITIES,
    PLAYER_DIM,
    PREV_ACTION_DIM,
    empty_encoded_obs,
    encode_v3_dict,
)
from .policy import CombatPolicy, PolicyConfig
from .ppo import save_checkpoint
from .room_catalog import GotoRoomSlot, RoomCatalog, RoomSpec


def _default_category_weights() -> dict[str, float]:
    return {
        "normal_1x1": 0.10,
        "normal_large": 0.12,
        "normal_narrow": 0.06,
        "normal_lshape": 0.06,
        "normal_crowded": 0.14,
        "normal_obstacle": 0.10,
        "normal_fire": 0.08,
        "boss": 0.18,
        "miniboss": 0.10,
        "cleared_obstacle": 0.06,
    }


def parse_boss_hp_curriculum(spec: str | None) -> tuple[tuple[float, float], ...]:
    """Parse a stepped Boss/Miniboss HP curriculum string.

    Examples:
      "1.0"                          -> ((0.0, 1.0),)
      "0.0:0.25,0.25:0.55,0.55:1.0"  -> ((0.0, 0.25), (0.25, 0.55), (0.55, 1.0))
    Each entry is `<start_progress>:<hp_fraction>` with `hp_fraction` in [0.05, 1.0].
    """
    if spec is None or not str(spec).strip():
        return ((0.0, 1.0),)
    raw = str(spec).strip()
    if ":" not in raw and "," not in raw:
        val = float(np.clip(float(raw), 0.05, 1.0))
        return ((0.0, val),)
    stages: list[tuple[float, float]] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid curriculum stage {part!r}; expected '<progress>:<hp_fraction>'")
        p_str, f_str = part.split(":", 1)
        prog = float(np.clip(float(p_str.strip()), 0.0, 1.0))
        frac = float(np.clip(float(f_str.strip()), 0.05, 1.0))
        stages.append((prog, frac))
    if not stages:
        return ((0.0, 1.0),)
    stages.sort(key=lambda x: x[0])
    return tuple(stages)


def scheduled_boss_hp_fraction(
    progress: float,
    schedule: Sequence[tuple[float, float]],
) -> float:
    """Return the active Boss/Miniboss HP fraction for normalized training `progress` in [0, 1]."""
    if not schedule:
        return 1.0
    p = float(np.clip(progress, 0.0, 1.0))
    active = float(schedule[0][1])
    for threshold, frac in schedule:
        if p + 1e-9 >= float(threshold):
            active = float(frac)
        else:
            break
    return float(np.clip(active, 0.05, 1.0))


@dataclass
class M3PPOConfig:
    # Environment & rollout
    num_envs: int = 16
    rollout_steps: int = 128
    chunk_len: int = 16
    horizon: int = 720
    total_env_steps: int = 1_200_000
    rotate_every_updates: int = 2
    port: int = 28620
    seed: int = 103

    # Real room category sampling weights
    category_weights: dict[str, float] = field(default_factory=_default_category_weights)

    # Non-truncating slot rotation: protect in-flight long fights (Boss/Miniboss/Large) until finished
    max_episodes_per_room: int = 3
    protect_fight_min_steps: int = 30

    # Stepped Boss/Miniboss HP curriculum: tuple of (start_progress_frac, boss_hp_fraction)
    boss_hp_curriculum: tuple[tuple[float, float], ...] = ((0.0, 1.0),)

    # Domain randomization for multi-room/multi-floor generalization
    stats_rand_prob: float = 0.0
    low_hp_start_prob: float = 0.20

    # PPO optimization
    lr: float = 3e-4
    lr_final: float = 3e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_final: float = 0.003
    aux_aim_coef: float = 0.08
    aux_nav_coef: float = 0.25
    ppo_epochs: int = 4
    minibatch_chunks: int = 32
    max_grad_norm: float = 0.5

    # Policy architecture (v2: IMPALA ResNet CNN + CoordConv + 2-layer Entity Self-Attn + 8q Cross-Attn + 512 LSTM)
    hidden_dim: int = 512
    entity_dim: int = 160
    n_queries: int = 8
    n_attn_heads: int = 8
    n_entity_layers: int = 2
    use_gru: bool = True
    rnn_type: str = "lstm"
    arch_version: str = "v2"
    use_aux_nav: bool = True
    use_anim_emb: bool = False
    use_local_crop: bool = True

    # Goal shaping & sampling config
    goal_cfg: GoalRewardConfig = field(default_factory=GoalRewardConfig)

    # Runtime / logging
    device: str = "cuda"
    log_interval: int = 5
    save_interval: int = 25


class M3RolloutBuffer:
    """Fixed-shape (T, N) rollout buffer with full-room canvas, rich entity ids, aux labels, and GRU/LSTM hiddens."""

    def __init__(self, rollout_steps: int, num_envs: int, hidden_dim: int, hidden_slots: int = 1) -> None:
        t, n = rollout_steps, num_envs
        self.t = t
        self.n = n
        self.hidden_dim = hidden_dim
        self.hidden_slots = hidden_slots
        self.ptr = 0

        self.player = np.zeros((t, n, PLAYER_DIM), dtype=np.float32)
        self.canvas = np.zeros((t, n, CANVAS_CHANNELS, CANVAS_H, CANVAS_W), dtype=np.float32)
        self.entities = np.zeros((t, n, MAX_ENTITIES, ENTITY_NUM_DIM), dtype=np.float32)
        self.entity_type = np.zeros((t, n, MAX_ENTITIES), dtype=np.int64)
        self.entity_variant = np.zeros((t, n, MAX_ENTITIES), dtype=np.int64)
        self.entity_kind = np.zeros((t, n, MAX_ENTITIES), dtype=np.int64)
        self.entity_anim = np.zeros((t, n, MAX_ENTITIES), dtype=np.int64)
        self.entity_mask = np.zeros((t, n, MAX_ENTITIES), dtype=bool)
        self.prev_action = np.zeros((t, n, PREV_ACTION_DIM), dtype=np.float32)
        self.goal = np.zeros((t, n, GOAL_DIM), dtype=np.float32)
        self.aim_label = np.zeros((t, n), dtype=np.int64)
        self.nav_label = np.full((t, n), -1, dtype=np.int64)

        self.moves = np.zeros((t, n), dtype=np.int64)
        self.shoots = np.zeros((t, n), dtype=np.int64)
        self.logp = np.zeros((t, n), dtype=np.float32)
        self.rewards = np.zeros((t, n), dtype=np.float32)
        self.episode_starts = np.zeros((t, n), dtype=np.float32)
        self.step_dones = np.zeros((t, n), dtype=np.float32)
        self.values = np.zeros((t, n), dtype=np.float32)
        self.hiddens = np.zeros((t, n, hidden_slots, hidden_dim), dtype=np.float32)

        self.advantages = np.zeros((t, n), dtype=np.float32)
        self.returns = np.zeros((t, n), dtype=np.float32)

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        obs_batch: Mapping[str, np.ndarray],
        nav_labels: np.ndarray,
        hidden_before: np.ndarray,
        episode_start: np.ndarray,
        move: np.ndarray,
        shoot: np.ndarray,
        logp: np.ndarray,
        value: np.ndarray,
        reward: np.ndarray,
        step_done: np.ndarray,
    ) -> None:
        i = self.ptr
        self.player[i] = obs_batch["player"]
        self.canvas[i] = obs_batch["canvas"]
        self.entities[i] = obs_batch["entities"]
        self.entity_type[i] = obs_batch["entity_type"]
        self.entity_variant[i] = obs_batch["entity_variant"]
        self.entity_kind[i] = obs_batch["entity_kind"]
        self.entity_anim[i] = obs_batch["entity_anim"]
        self.entity_mask[i] = obs_batch["entity_mask"]
        self.prev_action[i] = obs_batch["prev_action"]
        self.goal[i] = obs_batch["goal"]
        self.aim_label[i] = obs_batch["aim_label"]
        self.nav_label[i] = nav_labels

        if hidden_before.ndim == 2:
            self.hiddens[i] = hidden_before[:, None, :]
        else:
            self.hiddens[i] = hidden_before
        self.episode_starts[i] = episode_start
        self.moves[i] = move
        self.shoots[i] = shoot
        self.logp[i] = logp
        self.values[i] = value
        self.rewards[i] = reward
        self.step_dones[i] = step_done
        self.ptr += 1

    def compute_gae(self, last_values: np.ndarray, gamma: float, gae_lambda: float) -> None:
        last_gae = np.zeros(self.n, dtype=np.float32)
        for step in reversed(range(self.t)):
            next_non_terminal = 1.0 - self.step_dones[step]
            next_val = last_values if step == self.t - 1 else self.values[step + 1]
            delta = self.rewards[step] + gamma * next_val * next_non_terminal - self.values[step]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[step] = last_gae
        self.returns = self.advantages + self.values


def unpack_batch_snapshots(vec_obs: Mapping[str, np.ndarray]) -> tuple[list[dict[str, np.ndarray] | None], list[RoomSnapshot]]:
    """Unpack each visible-v3 frame in `vec_obs` once into (raw_dict, RoomSnapshot)."""
    frames = vec_obs["frame"]
    lengths = vec_obs["length"]
    n = len(lengths)
    raws: list[dict[str, np.ndarray] | None] = []
    snaps: list[RoomSnapshot] = []
    for i in range(n):
        length = int(lengths[i])
        if length <= 0:
            raws.append(None)
            snaps.append(dead_snapshot())
        else:
            fd = decode_gym_obs({"frame": frames[i], "length": length})
            raws.append(fd)
            snaps.append(decode_v3_dict(fd))
    return raws, snaps


def encode_from_unpacked(
    raw_dicts: Sequence[dict[str, np.ndarray] | None],
    prev_moves: Sequence[int | None],
    prev_shoots: Sequence[int | None],
    goals: Sequence[GoalIntent | None],
    styles: Sequence[CombatStyle | None] | None = None,
) -> dict[str, np.ndarray]:
    """Encode already-unpacked visible-v3 dicts with active goals & styles into contiguous numpy batch arrays."""
    n = len(raw_dicts)
    player = np.empty((n, PLAYER_DIM), dtype=np.float32)
    canvas = np.empty((n, CANVAS_CHANNELS, CANVAS_H, CANVAS_W), dtype=np.float32)
    entities = np.empty((n, MAX_ENTITIES, ENTITY_NUM_DIM), dtype=np.float32)
    entity_type = np.empty((n, MAX_ENTITIES), dtype=np.int64)
    entity_variant = np.empty((n, MAX_ENTITIES), dtype=np.int64)
    entity_kind = np.empty((n, MAX_ENTITIES), dtype=np.int64)
    entity_anim = np.empty((n, MAX_ENTITIES), dtype=np.int64)
    entity_mask = np.empty((n, MAX_ENTITIES), dtype=bool)
    prev_action = np.empty((n, PREV_ACTION_DIM), dtype=np.float32)
    goal = np.empty((n, GOAL_DIM), dtype=np.float32)
    aim_label = np.empty((n,), dtype=np.int64)

    for i in range(n):
        fd = raw_dicts[i]
        st = None if styles is None else styles[i]
        if fd is None:
            enc = empty_encoded_obs(prev_move=prev_moves[i], prev_shoot=prev_shoots[i], goal=goals[i], style=st)
        else:
            enc = encode_v3_dict(fd, prev_move=prev_moves[i], prev_shoot=prev_shoots[i], goal=goals[i], style=st)
        player[i] = enc.player
        canvas[i] = enc.canvas
        entities[i] = enc.entities
        entity_type[i] = enc.entity_type
        entity_variant[i] = enc.entity_variant
        entity_kind[i] = enc.entity_kind
        entity_anim[i] = enc.entity_anim
        entity_mask[i] = enc.entity_mask
        prev_action[i] = enc.prev_action
        goal[i] = enc.goal
        aim_label[i] = enc.aim_label

    return {
        "player": player,
        "canvas": canvas,
        "entities": entities,
        "entity_type": entity_type,
        "entity_variant": entity_variant,
        "entity_kind": entity_kind,
        "entity_anim": entity_anim,
        "entity_mask": entity_mask,
        "prev_action": prev_action,
        "goal": goal,
        "aim_label": aim_label,
    }


def load_warmstart_weights(
    policy: CombatPolicy,
    ckpt_path: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    """Warm-start CombatPolicy from an exact or legacy checkpoint by transferring all
    matching-shape parameters plus block-aligned slices of expanded layers
    (player_enc.0, queries, canvas_cnn.0, entity_enc.0, and fusion.0)."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    src_sd = ckpt["policy_state_dict"]
    src_cfg = ckpt.get("policy_config", {})
    dst_sd = policy.state_dict()
    merged: dict[str, torch.Tensor] = {}
    transferred: list[str] = []
    adapted: list[str] = []

    src_ed = int(src_cfg.get("entity_dim", policy.config.entity_dim))
    src_nq = int(src_cfg.get("n_queries", src_sd["queries"].shape[0] if "queries" in src_sd else 4))
    dst_nq = policy.config.n_queries
    dst_ed = policy.config.entity_dim
    src_has_local = "local_cnn.0.weight" in src_sd
    dst_has_local = policy.local_cnn is not None

    for k, dst_v in dst_sd.items():
        if k in src_sd and src_sd[k].shape == dst_v.shape:
            merged[k] = src_sd[k]
            transferred.append(k)
        elif k == "player_enc.0.weight" and k in src_sd:
            src_w = src_sd[k]
            if src_w.ndim == 2 and src_w.shape[0] == dst_v.shape[0]:
                # Align player numeric block + prev_action(14) + goal(8)
                tail_dim = PREV_ACTION_DIM + GOAL_DIM
                src_p = int(src_cfg.get("player_dim", src_w.shape[1] - tail_dim))
                dst_p = policy.config.player_dim
                w = dst_v.clone() * 0.1
                n_copy = min(max(0, src_p), dst_p)
                if n_copy > 0:
                    w[:, :n_copy] = src_w[:, :n_copy]
                if src_p >= 0 and src_p + tail_dim <= src_w.shape[1] and dst_p + tail_dim <= dst_v.shape[1]:
                    w[:, dst_p : dst_p + tail_dim] = src_w[:, src_p : src_p + tail_dim]
                merged[k] = w
                adapted.append(k)
        elif k == "queries" and k in src_sd:
            src_q = src_sd[k]
            if src_q.ndim == 2 and src_q.shape[1] == dst_v.shape[1]:
                w = dst_v.clone() * 0.1
                nq_copy = min(src_q.shape[0], dst_v.shape[0])
                w[:nq_copy] = src_q[:nq_copy]
                merged[k] = w
                adapted.append(k)
        elif k == "canvas_cnn.0.weight" and k in src_sd:
            src_w = src_sd[k]
            if src_w.ndim == 4 and src_w.shape[0] == dst_v.shape[0] and src_w.shape[2:] == dst_v.shape[2:]:
                c_shared = min(src_w.shape[1], dst_v.shape[1])
                w = dst_v.clone() * 0.1
                w[:, :c_shared] = src_w[:, :c_shared]
                merged[k] = w
                adapted.append(k)
        elif k == "entity_enc.0.weight" and k in src_sd:
            src_w = src_sd[k]
            if src_w.ndim == 2 and src_w.shape[0] == dst_v.shape[0]:
                # Align numeric columns (e.g. 28/30 -> 31) and embedding columns (type 24 + variant 12 + kind 8)
                src_use_anim = bool(src_cfg.get("use_anim_emb", "anim_emb.weight" in src_sd))
                src_num = int(src_cfg.get("entity_num_dim", src_w.shape[1] - (56 if src_use_anim else 44)))
                dst_num = policy.config.entity_num_dim
                w = dst_v.clone() * 0.1
                n_copy = min(max(0, src_num), dst_num)
                if n_copy > 0:
                    w[:, :n_copy] = src_w[:, :n_copy]
                # Copy type(24) + variant(12) + kind(8) = 44 embedding cols
                if src_num >= 0 and src_num + 44 <= src_w.shape[1] and dst_num + 44 <= dst_v.shape[1]:
                    w[:, dst_num : dst_num + 44] = src_w[:, src_num : src_num + 44]
                merged[k] = w
                adapted.append(k)
        elif k == "fusion.0.weight" and k in src_sd and src_sd[k].shape[0] == dst_v.shape[0]:
            src_w = src_sd[k]
            w = dst_v.clone() * 0.1
            if src_ed == dst_ed:
                # Block-aligned copy: [p_feat(128), e_summary(nq*ed), c_feat(128), local_feat(64)]
                w[:, :128] = src_w[:, :128]
                e_copy = min(src_nq, dst_nq) * dst_ed
                w[:, 128 : 128 + e_copy] = src_w[:, 128 : 128 + e_copy]
                src_c0 = 128 + src_nq * src_ed
                dst_c0 = 128 + dst_nq * dst_ed
                if src_c0 + 128 <= src_w.shape[1] and dst_c0 + 128 <= dst_v.shape[1]:
                    w[:, dst_c0 : dst_c0 + 128] = src_w[:, src_c0 : src_c0 + 128]
                if src_has_local and dst_has_local:
                    src_l0 = src_c0 + 128
                    dst_l0 = dst_c0 + 128
                    if src_l0 + 64 <= src_w.shape[1] and dst_l0 + 64 <= dst_v.shape[1]:
                        w[:, dst_l0 : dst_l0 + 64] = src_w[:, src_l0 : src_l0 + 64]
            else:
                c_shared = min(src_w.shape[1], dst_v.shape[1])
                w[:, :c_shared] = src_w[:, :c_shared]
            merged[k] = w
            adapted.append(k)

    policy.load_state_dict(merged, strict=False)
    if len(transferred) < 8:
        raise RuntimeError(f"Warm-start checkpoint {ckpt_path} had too few matching keys ({len(transferred)})")
    ckpt["_warmstart_info"] = {
        "transferred_keys": len(transferred),
        "adapted_keys": adapted,
    }
    return ckpt


def ppo_update_m3(
    policy: CombatPolicy,
    optimizer: torch.optim.Optimizer,
    buf: M3RolloutBuffer,
    cfg: M3PPOConfig,
    device: torch.device,
    *,
    ent_coef: float,
) -> dict[str, float]:
    """Run chunked recurrent PPO + aux_aim + aux_nav updates on one M3 rollout buffer."""
    t, n = buf.t, buf.n
    cl = cfg.chunk_len
    if t % cl != 0:
        raise ValueError(f"rollout_steps ({t}) must be divisible by chunk_len ({cl})")
    n_chunks_per_env = t // cl
    total_chunks = n * n_chunks_per_env

    def _to_chunks(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        trans = np.swapaxes(arr, 0, 1)
        reshaped = trans.reshape(total_chunks, cl, *arr.shape[2:])
        return torch.as_tensor(reshaped, dtype=dtype, device=device)

    obs_chunks = {
        "player": _to_chunks(buf.player, torch.float32),
        "canvas": _to_chunks(buf.canvas, torch.float32),
        "entities": _to_chunks(buf.entities, torch.float32),
        "entity_type": _to_chunks(buf.entity_type, torch.long),
        "entity_variant": _to_chunks(buf.entity_variant, torch.long),
        "entity_kind": _to_chunks(buf.entity_kind, torch.long),
        "entity_anim": _to_chunks(buf.entity_anim, torch.long),
        "entity_mask": _to_chunks(buf.entity_mask, torch.bool),
        "prev_action": _to_chunks(buf.prev_action, torch.float32),
        "goal": _to_chunks(buf.goal, torch.float32),
    }
    aim_chunks = _to_chunks(buf.aim_label, torch.long)
    nav_chunks = _to_chunks(buf.nav_label, torch.long)
    starts_chunks = _to_chunks(buf.episode_starts, torch.float32)
    moves_chunks = _to_chunks(buf.moves, torch.long)
    shoots_chunks = _to_chunks(buf.shoots, torch.long)
    old_logp_chunks = _to_chunks(buf.logp, torch.float32)
    old_val_chunks = _to_chunks(buf.values, torch.float32)
    adv_chunks = _to_chunks(buf.advantages, torch.float32)
    ret_chunks = _to_chunks(buf.returns, torch.float32)
    h_chunks = np.swapaxes(buf.hiddens, 0, 1).reshape(total_chunks, cl, buf.hidden_slots, buf.hidden_dim)[:, 0, :, :]
    init_h_chunks = torch.as_tensor(h_chunks, dtype=torch.float32, device=device)

    mb_size = max(1, min(cfg.minibatch_chunks, total_chunks))
    pg_losses: list[float] = []
    vf_losses: list[float] = []
    entropies: list[float] = []
    aux_aim_losses: list[float] = []
    aux_aim_accs: list[float] = []
    aux_nav_losses: list[float] = []
    aux_nav_accs: list[float] = []
    approx_kls: list[float] = []
    clip_fracs: list[float] = []

    policy.train()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for _epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(total_chunks, device=device)
        for start in range(0, total_chunks, mb_size):
            idx = perm[start : start + mb_size]
            mb_obs = {k: v[idx] for k, v in obs_chunks.items()}
            mb_starts = starts_chunks[idx]
            mb_h0 = init_h_chunks[idx].transpose(0, 1).contiguous()  # (hidden_slots, mb, hidden_dim)
            mb_moves = moves_chunks[idx]
            mb_shoots = shoots_chunks[idx]
            mb_old_logp = old_logp_chunks[idx]
            mb_old_val = old_val_chunks[idx]
            mb_ret = ret_chunks[idx]
            mb_adv = adv_chunks[idx]
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                new_logp, entropy, new_val, aux_aim_logits, aux_nav_logits = policy.evaluate_sequence_with_nav(
                    mb_obs, mb_starts, mb_h0, mb_moves, mb_shoots
                )
            log_ratio = new_logp - mb_old_logp
            ratio = log_ratio.exp()

            pg1 = -mb_adv * ratio
            pg2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            pg_loss = torch.max(pg1, pg2).mean()

            if cfg.vf_clip_eps > 0:
                val_clipped = mb_old_val + torch.clamp(new_val - mb_old_val, -cfg.vf_clip_eps, cfg.vf_clip_eps)
                vf_loss = 0.5 * torch.max((new_val - mb_ret).pow(2), (val_clipped - mb_ret).pow(2)).mean()
            else:
                vf_loss = 0.5 * (new_val - mb_ret).pow(2).mean()

            ent_mean = entropy.mean()

            mb_aim = aim_chunks[idx].reshape(-1)
            # Only supervise aux_aim on unobstructed cardinal hits (mb_aim > 0) so off-axis
            # tear-angling states are never biased toward NONE while rock-blocked states are ignored.
            valid_aim = mb_aim > 0
            if cfg.aux_aim_coef > 0 and valid_aim.any():
                logits_flat = aux_aim_logits.reshape(-1, aux_aim_logits.shape[-1])[valid_aim]
                targets_flat = mb_aim[valid_aim]
                aux_aim_loss = F.cross_entropy(logits_flat, targets_flat)
                aux_aim_acc = float((logits_flat.argmax(dim=-1) == targets_flat).float().mean().item())
            else:
                aux_aim_loss = new_val.new_zeros(())
                aux_aim_acc = 0.0

            mb_nav = nav_chunks[idx].reshape(-1)
            valid_nav = mb_nav >= 0
            if cfg.aux_nav_coef > 0 and aux_nav_logits is not None and valid_nav.any():
                nav_flat = aux_nav_logits.reshape(-1, aux_nav_logits.shape[-1])[valid_nav]
                nav_targets = mb_nav[valid_nav]
                aux_nav_loss = F.cross_entropy(nav_flat, nav_targets)
                aux_nav_acc = float((nav_flat.argmax(dim=-1) == nav_targets).float().mean().item())
            else:
                aux_nav_loss = new_val.new_zeros(())
                aux_nav_acc = 0.0

            loss = (
                pg_loss
                + cfg.vf_coef * vf_loss
                - ent_coef * ent_mean
                + cfg.aux_aim_coef * aux_aim_loss
                + cfg.aux_nav_coef * aux_nav_loss
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                clip_frac = float(((ratio - 1.0).abs() > cfg.clip_eps).float().mean().item())
            pg_losses.append(float(pg_loss.item()))
            vf_losses.append(float(vf_loss.item()))
            entropies.append(float(ent_mean.item()))
            aux_aim_losses.append(float(aux_aim_loss.item()))
            aux_aim_accs.append(aux_aim_acc)
            aux_nav_losses.append(float(aux_nav_loss.item()))
            aux_nav_accs.append(aux_nav_acc)
            approx_kls.append(approx_kl)
            clip_fracs.append(clip_frac)

    return {
        "pg_loss": float(np.mean(pg_losses)),
        "vf_loss": float(np.mean(vf_losses)),
        "entropy": float(np.mean(entropies)),
        "aux_aim_loss": float(np.mean(aux_aim_losses)),
        "aux_aim_acc": float(np.mean(aux_aim_accs)),
        "aux_nav_loss": float(np.mean(aux_nav_losses)),
        "aux_nav_acc": float(np.mean(aux_nav_accs)),
        "approx_kl": float(np.mean(approx_kls)),
        "clip_frac": float(np.mean(clip_fracs)),
    }


def _obs_to_device(obs_np: Mapping[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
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


def train_m3_ppo(
    *,
    train_catalog: RoomCatalog,
    run_dir: str | Path,
    cfg: M3PPOConfig,
    init_from: str | Path | None = None,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Run M3 multi-goal PPO training on real AB+ rooms (normal, large, Boss, Miniboss)."""
    if len(train_catalog) == 0:
        raise ValueError("train_catalog is empty")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    out_dir = Path(run_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")

    p_cfg = PolicyConfig(
        hidden_dim=cfg.hidden_dim,
        entity_dim=cfg.entity_dim,
        n_queries=cfg.n_queries,
        n_attn_heads=cfg.n_attn_heads,
        n_entity_layers=cfg.n_entity_layers,
        use_gru=cfg.use_gru,
        rnn_type=cfg.rnn_type,
        arch_version=cfg.arch_version,
        use_aux_nav=cfg.use_aux_nav,
        use_anim_emb=cfg.use_anim_emb,
        use_local_crop=cfg.use_local_crop,
    )
    policy = CombatPolicy(p_cfg).to(device)
    n_params = sum(p.numel() for p in policy.parameters())
    print(
        f"[m3_ppo] Policy arch={p_cfg.arch_version} rnn={p_cfg.rnn_type} hidden={p_cfg.hidden_dim} "
        f"ent={p_cfg.entity_dim}x{p_cfg.n_entity_layers}L nq={p_cfg.n_queries} params={n_params:,}",
        flush=True,
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    global_steps = 0
    start_update = 0
    best_score = -1e9
    if resume_from is not None:
        ckpt = torch.load(Path(resume_from), map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_steps = int(ckpt.get("global_steps", 0))
        start_update = int(ckpt.get("update_idx", 0))
        prev_best = ckpt.get("metrics", {}).get("composite_score")
        if prev_best is not None:
            best_score = float(prev_best)
        print(f"[m3_ppo] Resumed from {resume_from} at step {global_steps} (best_score={best_score:.4f})", flush=True)
    elif init_from is not None:
        src_ckpt = load_warmstart_weights(policy, init_from, device)
        print(
            f"[m3_ppo] Warm-started weights from {init_from} "
            f"(info={src_ckpt.get('_warmstart_info')}, fresh Adam lr={cfg.lr})",
            flush=True,
        )

    n = cfg.num_envs
    buf = M3RolloutBuffer(cfg.rollout_steps, n, cfg.hidden_dim, hidden_slots=policy.hidden_slots)
    start_steps = 0 if resume_from is not None else global_steps
    steps_per_update = n * cfg.rollout_steps
    total_updates = max(1, (cfg.total_env_steps - global_steps + steps_per_update - 1) // steps_per_update)

    trackers = [GoalEpisodeTracker(cfg.goal_cfg) for _ in range(n)]
    slot_categories: list[str] = ["normal_1x1"] * n
    slot_completed_eps = np.zeros(n, dtype=np.int64)
    slot_recorded_clear = np.zeros(n, dtype=bool)
    slot_boss_hp = np.ones(n, dtype=np.float32)

    clear_1x1_win: deque[float] = deque(maxlen=150)
    clear_large_win: deque[float] = deque(maxlen=150)
    clear_norm_win: deque[float] = deque(maxlen=150)
    clear_boss_win: deque[float] = deque(maxlen=100)
    clear_mini_win: deque[float] = deque(maxlen=100)
    no_hit_clear_win: deque[float] = deque(maxlen=200)
    clear_hurt_win: deque[float] = deque(maxlen=200)
    goto_cell_win: deque[float] = deque(maxlen=150)
    hold_win: deque[float] = deque(maxlen=150)
    std_clear_steps: deque[int] = deque(maxlen=100)
    spd_clear_steps: deque[int] = deque(maxlen=100)
    std_clear_hurt: deque[float] = deque(maxlen=100)
    spd_clear_hurt: deque[float] = deque(maxlen=100)
    ep_returns: deque[float] = deque(maxlen=200)
    ep_hurts: deque[float] = deque(maxlen=200)
    ep_lens: deque[int] = deque(maxlen=200)
    switch_count_total = 0

    cur_ep_ret = np.zeros(n, dtype=np.float32)
    cur_ep_len = np.zeros(n, dtype=np.int64)
    prev_moves: list[int | None] = [None] * n
    prev_shoots: list[int | None] = [None] * n
    episode_starts = np.ones(n, dtype=np.float32)
    active_goals: list[GoalIntent | None] = [None] * n
    active_styles: list[CombatStyle] = [CombatStyle.STEADY] * n
    nav_labels = np.full(n, -1, dtype=np.int64)

    init_run_frac = min(1.0, (global_steps - start_steps) / max(1, cfg.total_env_steps - start_steps))
    final_boss_hp = scheduled_boss_hp_fraction(1.0, cfg.boss_hp_curriculum)
    active_boss_hp = scheduled_boss_hp_fraction(init_run_frac, cfg.boss_hp_curriculum)

    def _sample_stats_offsets() -> tuple[float, float, float, float, float] | None:
        if cfg.stats_rand_prob <= 0.0 or float(rng.random()) >= cfg.stats_rand_prob:
            return None
        # Realistic Basement..Depths build range offsets on top of Isaac base (1.0, 3.5, 1.0, 10.0, 260.0)
        return (
            float(rng.uniform(-0.15, 0.35)),   # move_speed
            float(rng.uniform(-0.50, 2.50)),   # damage
            float(rng.uniform(-0.15, 0.25)),   # shot_speed
            float(rng.uniform(-2.50, 1.00)),   # tears (negative = faster firing)
            float(rng.uniform(-30.0, 80.0)),   # range
        )

    def _sample_slot_start(i: int, boss_hp_frac: float) -> dict[str, Any]:
        spec, cleared_flag = train_catalog.sample_weighted(rng, cfg.category_weights)
        cat = "cleared_obstacle" if cleared_flag else spec.category
        slot_categories[i] = cat
        slot_completed_eps[i] = 0
        slot_recorded_clear[i] = False
        eff_boss_hp = float(boss_hp_frac) if cat in ("boss", "miniboss") else 1.0
        slot_boss_hp[i] = eff_boss_hp
        rseed = int(rng.integers(1, 2**31 - 1))
        # Simulate multi-room low-HP survival pressure on a subset of normal/large rooms
        if (not cleared_flag) and cat not in ("boss", "miniboss") and float(rng.random()) < cfg.low_hp_start_prob:
            start_hp = int(rng.integers(2, 6))  # 1..2.5 hearts
        else:
            start_hp = 6
        goto_payload: dict[str, Any] = {
            "command": spec.command,
            "seed": rseed,
            "cleared": cleared_flag,
            "player_hp": start_hp,
            "boss_hp_fraction": eff_boss_hp,
        }
        stats_off = _sample_stats_offsets()
        if stats_off is not None:
            goto_payload["stats"] = stats_off
        return {"goto": goto_payload, "park": True}

    def build_goto_starts(boss_hp_frac: float, mask: np.ndarray | None = None) -> list[dict[str, Any]]:
        starts: list[dict[str, Any]] = []
        for i in range(n):
            if mask is None or bool(mask[i]):
                starts.append(_sample_slot_start(i, boss_hp_frac))
            else:
                starts.append({"reuse": True})
        return starts

    def compute_rotate_mask(*, force_all: bool = False) -> np.ndarray:
        """Select slots eligible for room rotation without truncating in-progress Boss/Large fights."""
        if force_all:
            return np.ones(n, dtype=bool)
        rmask = np.zeros(n, dtype=bool)
        for i in range(n):
            cat = slot_categories[i]
            tr = trackers[i]
            in_protected_fight = (
                cat in ("boss", "miniboss", "normal_large")
                and tr.mode_tag == "clear"
                and (
                    slot_completed_eps[i] == 0
                    or tr.segment_steps >= cfg.protect_fight_min_steps
                )
            )
            if in_protected_fight:
                continue
            stale_boss_hp = cat in ("boss", "miniboss") and abs(float(slot_boss_hp[i]) - active_boss_hp) > 1e-4
            if stale_boss_hp or slot_completed_eps[i] >= cfg.max_episodes_per_room or slot_completed_eps[i] >= 1:
                rmask[i] = True
        return rmask

    progress_path = out_dir / "progress.jsonl"
    t_wall0 = time.perf_counter()

    with IsaacBatch(
        n,
        port=cfg.port,
        task="floor",
        horizon=cfg.horizon + 16,
        profile=None,
        copy=False,
        slot_cls=GotoRoomSlot,
    ) as vec:
        vec_obs, _ = vec.reset(options={"starts": build_goto_starts(active_boss_hp)})
        raw_dicts, snaps = unpack_batch_snapshots(vec_obs)
        for i in range(n):
            g_i, st_i, nav_i = trackers[i].reset(snaps[i], rng, room_category=slot_categories[i])
            active_goals[i] = g_i
            active_styles[i] = st_i
            nav_labels[i] = nav_i
        obs_np = encode_from_unpacked(raw_dicts, prev_moves, prev_shoots, active_goals, active_styles)
        hidden = policy.init_hidden(n, device)

        last_metrics: dict[str, Any] = {}
        for u in range(start_update + 1, start_update + total_updates + 1):
            run_frac = min(1.0, (global_steps - start_steps) / max(1, cfg.total_env_steps - start_steps))
            cur_lr = cfg.lr + (cfg.lr_final - cfg.lr) * run_frac
            cur_ent = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * run_frac
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            next_boss_hp = scheduled_boss_hp_fraction(run_frac, cfg.boss_hp_curriculum)
            curriculum_advanced = abs(next_boss_hp - active_boss_hp) > 1e-4
            if curriculum_advanced:
                print(
                    f"[m3_ppo] Curriculum stage advanced: boss_hp_fraction {active_boss_hp:.2f} -> {next_boss_hp:.2f} "
                    f"at step {global_steps} (progress={run_frac*100:.1f}%)",
                    flush=True,
                )
                active_boss_hp = next_boss_hp
                clear_boss_win.clear()
                clear_mini_win.clear()
                if active_boss_hp >= final_boss_hp - 1e-4:
                    best_score = -1e9

            need_rotate = (
                curriculum_advanced
                or (
                    u > start_update + 1
                    and cfg.rotate_every_updates > 0
                    and (u - start_update - 1) % cfg.rotate_every_updates == 0
                )
            )
            if need_rotate:
                rot_mask = compute_rotate_mask(force_all=curriculum_advanced)
                if rot_mask.any():
                    rot_starts = build_goto_starts(active_boss_hp, mask=rot_mask)
                    if rot_mask.all():
                        vec_obs, _ = vec.reset(options={"starts": rot_starts})
                    else:
                        vec_obs, _ = vec.reset(options={"reset_mask": rot_mask, "starts": rot_starts})
                    rot_idx = np.where(rot_mask)[0]
                    for i in rot_idx:
                        length = int(vec_obs["length"][i])
                        if length <= 0:
                            raw_dicts[i] = None
                            snaps[i] = dead_snapshot()
                        else:
                            fd = decode_gym_obs({"frame": vec_obs["frame"][i], "length": length})
                            raw_dicts[i] = fd
                            snaps[i] = decode_v3_dict(fd)
                        cur_ep_ret[i] = 0.0
                        cur_ep_len[i] = 0
                        prev_moves[i] = None
                        prev_shoots[i] = None
                        episode_starts[i] = 1.0
                        g_i, st_i, nav_i = trackers[i].reset(snaps[i], rng, room_category=slot_categories[i])
                        active_goals[i] = g_i
                        active_styles[i] = st_i
                        nav_labels[i] = nav_i
                    obs_np = encode_from_unpacked(raw_dicts, prev_moves, prev_shoots, active_goals, active_styles)

            buf.reset()
            policy.eval()
            t_roll0 = time.perf_counter()
            roll_combat_steps = 0
            roll_noshoot_steps = 0
            roll_move_pairs = 0
            roll_move_flips = 0

            for _step in range(cfg.rollout_steps):
                keep_mask = torch.as_tensor(1.0 - episode_starts, dtype=torch.float32, device=device).view(1, n, 1)
                hidden = hidden * keep_mask
                hidden_before_np = hidden.detach().cpu().numpy().transpose(1, 0, 2)  # (N, hidden_slots, hidden_dim)

                obs_t = _obs_to_device(obs_np, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    move_t, shoot_t, logp_t, val_t, next_hidden = policy.act(obs_t, hidden, deterministic=False)

                move_np = move_t.cpu().numpy()
                shoot_np = shoot_t.cpu().numpy()
                logp_np = logp_t.cpu().numpy()
                val_np = val_t.cpu().numpy()

                codes = np.array(
                    [action_code(int(m), int(s), 0, 0, 0, 0) for m, s in zip(move_np, shoot_np)],
                    dtype=np.int64,
                )
                next_vec_obs, native_rewards, env_term, env_trunc, info = vec.step(codes)
                next_raws, next_snaps = unpack_batch_snapshots(next_vec_obs)

                shaped_rewards = np.empty(n, dtype=np.float32)
                done_mask = np.zeros(n, dtype=bool)
                next_nav_labels = np.full(n, -1, dtype=np.int64)

                events_arr = info.get("events", np.zeros(n, dtype=np.int64))
                death_arr = info.get("death", np.zeros(n, dtype=bool))

                for i in range(n):
                    info_i = {"events": int(events_arr[i]), "death": bool(death_arr[i])}
                    m_i = int(move_np[i])
                    s_i = int(shoot_np[i])
                    pm_i = prev_moves[i]
                    if snaps[i].in_combat:
                        roll_combat_steps += 1
                        if s_i == 0:
                            roll_noshoot_steps += 1
                        if pm_i is not None:
                            roll_move_pairs += 1
                            if m_i != pm_i:
                                roll_move_flips += 1
                    p_vec_i = obs_np["player"][i]
                    res = trackers[i].step(
                        snaps[i],
                        next_snaps[i],
                        float(native_rewards[i]),
                        bool(env_term[i]),
                        bool(env_trunc[i]),
                        info_i,
                        rng,
                        episode_horizon=cfg.horizon,
                        move_action=m_i,
                        shoot_action=s_i,
                        prev_move_action=pm_i,
                        ortho_lane_hit=p_vec_i[24:28],
                        ortho_clear_norm=p_vec_i[28:32],
                        wall_dists_norm=(float(p_vec_i[18]), float(p_vec_i[19]), float(p_vec_i[20]), float(p_vec_i[21])),
                        player_range=float(p_vec_i[13]) * 500.0,
                    )
                    shaped_rewards[i] = res.reward
                    done_mask[i] = res.episode_done
                    active_goals[i] = res.active_goal
                    active_styles[i] = res.active_style
                    next_nav_labels[i] = res.nav_label
                    if res.switched:
                        switch_count_total += 1
                    if res.goal_outcome is not None and res.completed_kind is not None:
                        ok = 1.0 if res.goal_outcome == "success" else 0.0
                        if res.completed_kind == "clear":
                            # Record at most once per room visit so short easy rooms cannot bias win rates
                            if not bool(slot_recorded_clear[i]):
                                slot_recorded_clear[i] = True
                                cat = slot_categories[i]
                                if cat == "boss":
                                    clear_boss_win.append(ok)
                                elif cat == "miniboss":
                                    clear_mini_win.append(ok)
                                else:
                                    clear_norm_win.append(ok)
                                    if cat == "normal_large":
                                        clear_large_win.append(ok)
                                    else:
                                        clear_1x1_win.append(ok)
                            if res.goal_outcome == "success":
                                no_hit_clear_win.append(1.0 if res.completed_hurt <= 1e-4 else 0.0)
                                clear_hurt_win.append(float(res.completed_hurt))
                                if res.completed_style == CombatStyle.SPEEDRUN:
                                    spd_clear_steps.append(res.completed_steps)
                                    spd_clear_hurt.append(res.completed_hurt)
                                else:
                                    std_clear_steps.append(res.completed_steps)
                                    std_clear_hurt.append(res.completed_hurt)
                        elif res.completed_kind == "goto_cell":
                            goto_cell_win.append(ok)
                        elif res.completed_kind == "hold":
                            hold_win.append(ok)

                buf.add(
                    obs_np,
                    nav_labels.copy(),
                    hidden_before_np,
                    episode_starts.copy(),
                    move_np,
                    shoot_np,
                    logp_np,
                    val_np,
                    shaped_rewards,
                    done_mask.astype(np.float32),
                )

                cur_ep_ret += shaped_rewards
                cur_ep_len += 1
                global_steps += n
                hidden = next_hidden

                for i in range(n):
                    prev_moves[i] = int(move_np[i])
                    prev_shoots[i] = int(shoot_np[i])

                episode_starts = np.zeros(n, dtype=np.float32)
                if done_mask.any():
                    done_idx = np.where(done_mask)[0]
                    for i in done_idx:
                        slot_completed_eps[i] += 1
                        ep_returns.append(float(cur_ep_ret[i]))
                        ep_hurts.append(float(trackers[i].ep_hurt))
                        ep_lens.append(int(cur_ep_len[i]))
                        cur_ep_ret[i] = 0.0
                        cur_ep_len[i] = 0
                        prev_moves[i] = None
                        prev_shoots[i] = None
                        episode_starts[i] = 1.0

                    next_vec_obs, _ = vec.reset(options={"reset_mask": done_mask, "reuse": True})
                    for i in done_idx:
                        length = int(next_vec_obs["length"][i])
                        if length <= 0:
                            next_raws[i] = None
                            next_snaps[i] = dead_snapshot()
                        else:
                            fd = decode_gym_obs({"frame": next_vec_obs["frame"][i], "length": length})
                            next_raws[i] = fd
                            next_snaps[i] = decode_v3_dict(fd)
                        g_i, st_i, nav_i = trackers[i].reset(next_snaps[i], rng, room_category=slot_categories[i])
                        active_goals[i] = g_i
                        active_styles[i] = st_i
                        next_nav_labels[i] = nav_i

                raw_dicts = next_raws
                snaps = next_snaps
                nav_labels = next_nav_labels
                obs_np = encode_from_unpacked(raw_dicts, prev_moves, prev_shoots, active_goals, active_styles)

            t_roll = time.perf_counter() - t_roll0

            with torch.no_grad():
                keep_mask = torch.as_tensor(1.0 - episode_starts, dtype=torch.float32, device=device).view(1, n, 1)
                boot_h = hidden * keep_mask
                _, _, last_val_t, _, _ = policy.forward_step(_obs_to_device(obs_np, device), boot_h)
                last_vals = last_val_t.cpu().numpy()

            buf.compute_gae(last_vals, cfg.gamma, cfg.gae_lambda)
            t_upd0 = time.perf_counter()
            opt_stats = ppo_update_m3(policy, optimizer, buf, cfg, device, ent_coef=cur_ent)
            t_upd = time.perf_counter() - t_upd0

            wall_s = time.perf_counter() - t_wall0
            r_1x1 = float(np.mean(clear_1x1_win)) if clear_1x1_win else 0.0
            r_large = float(np.mean(clear_large_win)) if clear_large_win else 0.0
            r_norm = float(np.mean(clear_norm_win)) if clear_norm_win else 0.0
            r_boss = float(np.mean(clear_boss_win)) if clear_boss_win else 0.0
            r_mini = float(np.mean(clear_mini_win)) if clear_mini_win else 0.0
            r_no_hit = float(np.mean(no_hit_clear_win)) if no_hit_clear_win else 0.0
            mean_clear_hurt = float(np.mean(clear_hurt_win)) if clear_hurt_win else 0.0
            r_cell = float(np.mean(goto_cell_win)) if goto_cell_win else 0.0
            r_hold = float(np.mean(hold_win)) if hold_win else 0.0
            mean_hurt = float(np.mean(ep_hurts)) if ep_hurts else 0.0
            # Multi-room survival-aligned composite score: rewards zero-hit clears and penalizes face-tanking
            composite = (
                0.16 * r_1x1
                + 0.16 * r_large
                + 0.20 * r_boss
                + 0.14 * r_mini
                + 0.16 * r_no_hit
                + 0.12 * r_cell
                + 0.06 * r_hold
                - 0.12 * mean_clear_hurt
                - 0.03 * mean_hurt
            )

            metrics = {
                "update": u,
                "global_steps": global_steps,
                "wall_s": round(wall_s, 2),
                "env_sps": round(steps_per_update / max(t_roll + t_upd, 1e-6), 1),
                "rollout_s": round(t_roll, 3),
                "update_s": round(t_upd, 3),
                "lr": round(cur_lr, 6),
                "ent_coef": round(cur_ent, 5),
                "boss_hp_fraction": round(active_boss_hp, 3),
                "clear_1x1_rate": round(r_1x1, 4),
                "clear_large_rate": round(r_large, 4),
                "clear_norm_rate": round(r_norm, 4),
                "clear_boss_rate": round(r_boss, 4),
                "clear_mini_rate": round(r_mini, 4),
                "no_hit_clear_rate": round(r_no_hit, 4),
                "mean_clear_hurt": round(mean_clear_hurt, 3),
                "goto_cell_rate": round(r_cell, 4),
                "hold_rate": round(r_hold, 4),
                "steady_clear_steps": round(float(np.mean(std_clear_steps)), 1) if std_clear_steps else 0.0,
                "speedrun_clear_steps": round(float(np.mean(spd_clear_steps)), 1) if spd_clear_steps else 0.0,
                "steady_clear_hurt": round(float(np.mean(std_clear_hurt)), 3) if std_clear_hurt else 0.0,
                "speedrun_clear_hurt": round(float(np.mean(spd_clear_hurt)), 3) if spd_clear_hurt else 0.0,
                "composite_score": round(composite, 4),
                "mean_return": round(float(np.mean(ep_returns)), 4) if ep_returns else 0.0,
                "mean_hurt": round(mean_hurt, 3),
                "mean_ep_len": round(float(np.mean(ep_lens)), 1) if ep_lens else 0.0,
                "move_flip_rate": round(roll_move_flips / max(1, roll_move_pairs), 4),
                "noshoot_frac": round(roll_noshoot_steps / max(1, roll_combat_steps), 4),
                "mid_switches_total": switch_count_total,
                **{k: round(v, 5) for k, v in opt_stats.items()},
            }
            last_metrics = metrics
            with progress_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(metrics, ensure_ascii=False) + "\n")

            if u % cfg.log_interval == 0 or u == start_update + total_updates:
                print(
                    f"[m3 u={u:4d} steps={global_steps:7d}] sps={metrics['env_sps']:5.1f} "
                    f"bhp={active_boss_hp:.2f} "
                    f"c1={r_1x1*100:4.1f}% cL={r_large*100:4.1f}% boss={r_boss*100:4.1f}% mini={r_mini*100:4.1f}% "
                    f"nh={r_no_hit*100:4.1f}% ch={mean_clear_hurt:.2f} "
                    f"cell={r_cell*100:4.1f}% hold={r_hold*100:4.1f}% "
                    f"std(len={metrics['steady_clear_steps']:4.1f},h={metrics['steady_clear_hurt']:.2f}) "
                    f"spd(len={metrics['speedrun_clear_steps']:4.1f},h={metrics['speedrun_clear_hurt']:.2f}) "
                    f"nav={metrics['aux_nav_acc']*100:4.1f}% aim={metrics['aux_aim_acc']*100:4.1f}% "
                    f"flip={metrics['move_flip_rate']*100:4.1f}% nosht={metrics['noshoot_frac']*100:4.1f}% "
                    f"score={composite:+.3f}",
                    flush=True,
                )

            at_final_curriculum = active_boss_hp >= final_boss_hp - 1e-4
            ready_for_best = (
                at_final_curriculum
                and len(clear_norm_win) >= 25
                and len(goto_cell_win) >= 25
                and (cfg.category_weights.get("boss", 0.0) <= 0 or len(clear_boss_win) >= 15)
                and (cfg.category_weights.get("miniboss", 0.0) <= 0 or len(clear_mini_win) >= 10)
            )
            if ready_for_best and composite >= best_score:
                best_score = composite
                save_checkpoint(
                    out_dir / "best.pt",
                    policy=policy,
                    optimizer=optimizer,
                    cfg=cfg,  # type: ignore[arg-type]
                    global_steps=global_steps,
                    update_idx=u,
                    metrics=metrics,
                )

            if u % cfg.save_interval == 0 or u == start_update + total_updates:
                save_checkpoint(
                    out_dir / "latest.pt",
                    policy=policy,
                    optimizer=optimizer,
                    cfg=cfg,  # type: ignore[arg-type]
                    global_steps=global_steps,
                    update_idx=u,
                    metrics=metrics,
                )

    summary = {
        "run_dir": str(out_dir),
        "global_steps": global_steps,
        "best_composite_score": round(best_score, 4) if best_score > -1e8 else None,
        "final_metrics": last_metrics,
        "latest_ckpt": str(out_dir / "latest.pt"),
        "best_ckpt": str(out_dir / "best.pt") if (out_dir / "best.pt").exists() else str(out_dir / "latest.pt"),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
