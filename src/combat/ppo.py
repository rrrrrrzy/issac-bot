"""GPU Recurrent Factored-Head PPO trainer on AIsaac 0.2.0 IsaacBatch (move 9 x shoot 5)."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.schema_v3 import action_code

from .anchors import AnchorPool, RoomAnchor
from .obs_encoder import (
    CANVAS_CHANNELS,
    CANVAS_H,
    CANVAS_W,
    ENTITY_NUM_DIM,
    GOAL_DIM,
    MAX_ENTITIES,
    PLAYER_DIM,
    PREV_ACTION_DIM,
    encode_batch_obs,
)
from .policy import CombatPolicy, PolicyConfig


@dataclass
class PPOConfig:
    # Environment & rollout
    num_envs: int = 8
    rollout_steps: int = 128
    chunk_len: int = 16
    horizon: int = 240
    total_env_steps: int = 600_000
    rotate_every_updates: int = 2
    port: int = 28600
    seed: int = 42

    # Curriculum schedule: fraction of total steps restricted to `easy` tier before expanding
    easy_warmup_frac: float = 0.35

    # Reward tweaks (on top of IsaacEnv(task='room') native reward)
    escape_penalty: float = 0.5

    # PPO optimization
    lr: float = 3e-4
    lr_final: float = 5e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_final: float = 0.004
    aux_aim_coef: float = 0.20
    ppo_epochs: int = 4
    minibatch_chunks: int = 16
    max_grad_norm: float = 0.5

    # Policy architecture
    hidden_dim: int = 256
    entity_dim: int = 96
    use_gru: bool = True

    # Runtime / logging
    device: str = "cuda"
    log_interval: int = 5
    save_interval: int = 25


class RolloutBuffer:
    """Fixed-shape (T, N) rollout storage supporting chunked recurrent PPO updates."""

    def __init__(self, rollout_steps: int, num_envs: int, hidden_dim: int) -> None:
        t, n = rollout_steps, num_envs
        self.t = t
        self.n = n
        self.hidden_dim = hidden_dim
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

        self.moves = np.zeros((t, n), dtype=np.int64)
        self.shoots = np.zeros((t, n), dtype=np.int64)
        self.logp = np.zeros((t, n), dtype=np.float32)
        self.rewards = np.zeros((t, n), dtype=np.float32)
        # dones[step, env] = 1.0 if step starts a fresh episode (used to zero GRU hidden state)
        self.episode_starts = np.zeros((t, n), dtype=np.float32)
        # term_dones[step, env] = 1.0 if episode terminated/truncated AFTER step
        self.step_dones = np.zeros((t, n), dtype=np.float32)
        self.values = np.zeros((t, n), dtype=np.float32)
        self.hiddens = np.zeros((t, n, hidden_dim), dtype=np.float32)

        self.advantages = np.zeros((t, n), dtype=np.float32)
        self.returns = np.zeros((t, n), dtype=np.float32)

    def reset(self) -> None:
        self.ptr = 0

    def add(
        self,
        obs_batch: Mapping[str, np.ndarray],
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


def ppo_update(
    policy: CombatPolicy,
    optimizer: torch.optim.Optimizer,
    buf: RolloutBuffer,
    cfg: PPOConfig,
    device: torch.device,
    *,
    ent_coef: float,
) -> dict[str, float]:
    """Run chunked recurrent PPO + auxiliary aim updates on one rollout buffer."""
    t, n = buf.t, buf.n
    cl = cfg.chunk_len
    if t % cl != 0:
        raise ValueError(f"rollout_steps ({t}) must be divisible by chunk_len ({cl})")
    n_chunks_per_env = t // cl
    total_chunks = n * n_chunks_per_env

    def _to_chunks(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        # (T, N, ...) -> (N, T, ...) -> (N * n_chunks, cl, ...)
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
    starts_chunks = _to_chunks(buf.episode_starts, torch.float32)
    moves_chunks = _to_chunks(buf.moves, torch.long)
    shoots_chunks = _to_chunks(buf.shoots, torch.long)
    old_logp_chunks = _to_chunks(buf.logp, torch.float32)
    old_val_chunks = _to_chunks(buf.values, torch.float32)
    adv_chunks = _to_chunks(buf.advantages, torch.float32)
    ret_chunks = _to_chunks(buf.returns, torch.float32)
    # Initial hidden state at the start of each chunk: (total_chunks, hidden_dim)
    h_chunks = np.swapaxes(buf.hiddens, 0, 1).reshape(total_chunks, cl, buf.hidden_dim)[:, 0, :]
    init_h_chunks = torch.as_tensor(h_chunks, dtype=torch.float32, device=device)

    mb_size = max(1, min(cfg.minibatch_chunks, total_chunks))
    pg_losses: list[float] = []
    vf_losses: list[float] = []
    entropies: list[float] = []
    aux_losses: list[float] = []
    aux_accs: list[float] = []
    approx_kls: list[float] = []
    clip_fracs: list[float] = []

    policy.train()
    for _epoch in range(cfg.ppo_epochs):
        perm = torch.randperm(total_chunks, device=device)
        for start in range(0, total_chunks, mb_size):
            idx = perm[start : start + mb_size]
            mb_obs = {k: v[idx] for k, v in obs_chunks.items()}
            mb_starts = starts_chunks[idx]
            mb_h0 = init_h_chunks[idx].unsqueeze(0)  # (1, B, H)
            mb_moves = moves_chunks[idx]
            mb_shoots = shoots_chunks[idx]
            mb_old_logp = old_logp_chunks[idx]
            mb_old_val = old_val_chunks[idx]
            mb_ret = ret_chunks[idx]
            mb_adv = adv_chunks[idx]
            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

            new_logp, entropy, new_val, aux_logits = policy.evaluate_sequence(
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

            # Auxiliary public-geometry aim prediction loss (only where an enemy exists: aim_label > 0)
            mb_aim = aim_chunks[idx].reshape(-1)
            valid_aim = mb_aim > 0
            if cfg.aux_aim_coef > 0 and valid_aim.any():
                logits_flat = aux_logits.reshape(-1, aux_logits.shape[-1])[valid_aim]
                targets_flat = mb_aim[valid_aim]
                aux_loss = F.cross_entropy(logits_flat, targets_flat)
                aux_acc = float((logits_flat.argmax(dim=-1) == targets_flat).float().mean().item())
            else:
                aux_loss = new_val.new_zeros(())
                aux_acc = 0.0

            loss = pg_loss + cfg.vf_coef * vf_loss - ent_coef * ent_mean + cfg.aux_aim_coef * aux_loss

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
            aux_losses.append(float(aux_loss.item()))
            aux_accs.append(aux_acc)
            approx_kls.append(approx_kl)
            clip_fracs.append(clip_frac)

    return {
        "pg_loss": float(np.mean(pg_losses)),
        "vf_loss": float(np.mean(vf_losses)),
        "entropy": float(np.mean(entropies)),
        "aux_loss": float(np.mean(aux_losses)),
        "aux_acc": float(np.mean(aux_accs)),
        "approx_kl": float(np.mean(approx_kls)),
        "clip_frac": float(np.mean(clip_fracs)),
    }


def save_checkpoint(
    path: str | Path,
    *,
    policy: CombatPolicy,
    optimizer: torch.optim.Optimizer,
    cfg: PPOConfig,
    global_steps: int,
    update_idx: int,
    metrics: Mapping[str, Any],
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(
        {
            "policy_config": policy.config.to_dict(),
            "policy_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "ppo_config": asdict(cfg),
            "global_steps": int(global_steps),
            "update_idx": int(update_idx),
            "metrics": dict(metrics),
        },
        tmp,
    )
    tmp.replace(p)
    return p


def load_policy_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[CombatPolicy, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    p_cfg = PolicyConfig.from_dict(ckpt["policy_config"])
    policy = CombatPolicy(p_cfg).to(device)
    policy.load_state_dict(ckpt["policy_state_dict"])
    policy.eval()
    return policy, ckpt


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


def train_ppo(
    *,
    train_pool: AnchorPool,
    run_dir: str | Path,
    cfg: PPOConfig,
    resume_from: str | Path | None = None,
) -> dict[str, Any]:
    """Run full M2 PPO training loop on IsaacBatch(task='room') with curriculum anchor rotation."""
    if len(train_pool) == 0:
        raise ValueError("train_pool is empty")

    # Strict FP32 for exact rollout/update likelihood agreement
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir = Path(run_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")

    p_cfg = PolicyConfig(hidden_dim=cfg.hidden_dim, entity_dim=cfg.entity_dim, use_gru=cfg.use_gru)
    policy = CombatPolicy(p_cfg).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr, eps=1e-5)

    global_steps = 0
    start_update = 0
    if resume_from is not None:
        ckpt = torch.load(Path(resume_from), map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["policy_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_steps = int(ckpt.get("global_steps", 0))
        start_update = int(ckpt.get("update_idx", 0))

    easy_pool = train_pool.filter_tiers(["easy"])
    if len(easy_pool) == 0:
        easy_pool = train_pool

    def sample_anchor(frac: float) -> RoomAnchor:
        pool = easy_pool if frac < cfg.easy_warmup_frac else train_pool
        idx = int(rng.integers(0, len(pool)))
        return pool.anchors[idx]

    n = cfg.num_envs
    buf = RolloutBuffer(cfg.rollout_steps, n, cfg.hidden_dim)
    steps_per_update = n * cfg.rollout_steps
    total_updates = max(1, (cfg.total_env_steps - global_steps + steps_per_update - 1) // steps_per_update)

    ep_returns = deque(maxlen=200)
    ep_success = deque(maxlen=200)
    ep_deaths = deque(maxlen=200)
    ep_timeouts = deque(maxlen=200)
    ep_hurts = deque(maxlen=200)
    ep_lens = deque(maxlen=200)

    cur_ep_ret = np.zeros(n, dtype=np.float32)
    cur_ep_len = np.zeros(n, dtype=np.int64)
    prev_moves: list[int | None] = [None] * n
    prev_shoots: list[int | None] = [None] * n
    episode_starts = np.ones(n, dtype=np.float32)

    progress_path = out_dir / "progress.jsonl"
    best_score = -1e9
    t_wall0 = time.perf_counter()

    with IsaacBatch(
        n, port=cfg.port, task="room", horizon=cfg.horizon, profile=None, copy=False
    ) as vec:
        init_anchors = [sample_anchor(0.0) for _ in range(n)]
        starts = [{"state": train_pool.get_bytes(a), "park": True} for a in init_anchors]
        vec_obs, _ = vec.reset(options={"starts": starts})
        obs_np = encode_batch_obs(vec_obs, prev_moves, prev_shoots)
        hidden = policy.init_hidden(n, device)

        last_metrics: dict[str, Any] = {}
        for u in range(start_update + 1, start_update + total_updates + 1):
            frac = min(1.0, global_steps / max(1, cfg.total_env_steps))
            cur_lr = cfg.lr + (cfg.lr_final - cfg.lr) * frac
            cur_ent = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * frac
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            # Rotate all N workers to fresh combat room anchors IN PARALLEL at rollout boundaries
            # so mid-rollout resets stay on the ~5 ms live fork() fast path.
            if (
                u > start_update + 1
                and cfg.rotate_every_updates > 0
                and (u - start_update - 1) % cfg.rotate_every_updates == 0
                and len(train_pool) > 1
            ):
                rot_anchors = [sample_anchor(frac) for _ in range(n)]
                rot_starts = [{"state": train_pool.get_bytes(a), "park": True} for a in rot_anchors]
                vec_obs, _ = vec.reset(options={"starts": rot_starts})
                cur_ep_ret[:] = 0.0
                cur_ep_len[:] = 0
                prev_moves = [None] * n
                prev_shoots = [None] * n
                episode_starts[:] = 1.0
                hidden = policy.init_hidden(n, device)
                obs_np = encode_batch_obs(vec_obs, prev_moves, prev_shoots)

            buf.reset()
            policy.eval()
            t_roll0 = time.perf_counter()

            for _step in range(cfg.rollout_steps):
                # Zero hidden state on fresh episode starts BEFORE forwarding
                keep_mask = torch.as_tensor(1.0 - episode_starts, dtype=torch.float32, device=device).view(1, n, 1)
                hidden = hidden * keep_mask
                hidden_before_np = hidden.squeeze(0).detach().cpu().numpy()

                obs_t = _obs_to_device(obs_np, device)
                move_t, shoot_t, logp_t, val_t, next_hidden = policy.act(obs_t, hidden, deterministic=False)

                move_np = move_t.cpu().numpy()
                shoot_np = shoot_t.cpu().numpy()
                logp_np = logp_t.cpu().numpy()
                val_np = val_t.cpu().numpy()

                # Encode into Discrete(720) with all 4 utility heads strictly 0 (v1 contract)
                codes = np.array(
                    [action_code(int(m), int(s), 0, 0, 0, 0) for m, s in zip(move_np, shoot_np)],
                    dtype=np.int64,
                )
                next_vec_obs, rewards, term, trunc, info = vec.step(codes)
                rewards = np.asarray(rewards, dtype=np.float32)
                done = np.asarray(term | trunc, dtype=bool)

                left_room = np.asarray(info.get("left_room", np.zeros(n, dtype=bool)), dtype=bool)
                if left_room.any():
                    rewards = rewards - cfg.escape_penalty * left_room.astype(np.float32)

                buf.add(
                    obs_np,
                    hidden_before_np,
                    episode_starts.copy(),
                    move_np,
                    shoot_np,
                    logp_np,
                    val_np,
                    rewards,
                    done.astype(np.float32),
                )

                cur_ep_ret += rewards
                cur_ep_len += 1
                global_steps += n
                hidden = next_hidden

                for i in range(n):
                    prev_moves[i] = int(move_np[i])
                    prev_shoots[i] = int(shoot_np[i])

                episode_starts = np.zeros(n, dtype=np.float32)
                if done.any():
                    done_idx = np.where(done)[0]
                    succ_arr = np.asarray(info["success"], dtype=bool)
                    death_arr = np.asarray(info["death"], dtype=bool)
                    hurt_arr = np.asarray(info.get("hurt", np.zeros(n, dtype=np.float32)), dtype=np.float32)

                    for i in done_idx:
                        ep_returns.append(float(cur_ep_ret[i]))
                        ep_success.append(1.0 if succ_arr[i] else 0.0)
                        ep_deaths.append(1.0 if death_arr[i] else 0.0)
                        ep_timeouts.append(1.0 if (trunc[i] and not term[i]) else 0.0)
                        ep_hurts.append(float(hurt_arr[i]))
                        ep_lens.append(int(cur_ep_len[i]))
                        cur_ep_ret[i] = 0.0
                        cur_ep_len[i] = 0
                        prev_moves[i] = None
                        prev_shoots[i] = None
                        episode_starts[i] = 1.0

                    next_vec_obs, _ = vec.reset(options={"reset_mask": done, "reuse": True})

                obs_np = encode_batch_obs(next_vec_obs, prev_moves, prev_shoots)

            t_roll = time.perf_counter() - t_roll0

            # Bootstrap value for final observation
            with torch.no_grad():
                keep_mask = torch.as_tensor(1.0 - episode_starts, dtype=torch.float32, device=device).view(1, n, 1)
                boot_h = hidden * keep_mask
                _, _, last_val_t, _, _ = policy.forward_step(_obs_to_device(obs_np, device), boot_h)
                last_vals = last_val_t.cpu().numpy()

            buf.compute_gae(last_vals, cfg.gamma, cfg.gae_lambda)
            t_upd0 = time.perf_counter()
            opt_stats = ppo_update(policy, optimizer, buf, cfg, device, ent_coef=cur_ent)
            t_upd = time.perf_counter() - t_upd0

            wall_s = time.perf_counter() - t_wall0
            clear_rate = float(np.mean(ep_success)) if ep_success else 0.0
            metrics = {
                "update": u,
                "global_steps": global_steps,
                "wall_s": round(wall_s, 2),
                "env_sps": round(steps_per_update / max(t_roll + t_upd, 1e-6), 1),
                "rollout_s": round(t_roll, 3),
                "update_s": round(t_upd, 3),
                "lr": round(cur_lr, 6),
                "ent_coef": round(cur_ent, 5),
                "tier_stage": "easy" if frac < cfg.easy_warmup_frac else "all",
                "episodes_window": len(ep_returns),
                "clear_rate": round(clear_rate, 4),
                "death_rate": round(float(np.mean(ep_deaths)), 4) if ep_deaths else 0.0,
                "timeout_rate": round(float(np.mean(ep_timeouts)), 4) if ep_timeouts else 0.0,
                "mean_return": round(float(np.mean(ep_returns)), 4) if ep_returns else 0.0,
                "mean_hurt": round(float(np.mean(ep_hurts)), 3) if ep_hurts else 0.0,
                "mean_ep_len": round(float(np.mean(ep_lens)), 1) if ep_lens else 0.0,
                **{k: round(v, 5) for k, v in opt_stats.items()},
            }
            last_metrics = metrics
            with progress_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(metrics, ensure_ascii=False) + "\n")

            if u % cfg.log_interval == 0 or u == start_update + total_updates:
                print(
                    f"[ppo u={u:4d} steps={global_steps:7d} ({metrics['tier_stage']:4s})] "
                    f"sps={metrics['env_sps']:6.1f} clear={metrics['clear_rate']*100:5.1f}% "
                    f"ret={metrics['mean_return']:+.3f} hurt={metrics['mean_hurt']:.2f} "
                    f"len={metrics['mean_ep_len']:5.1f} ent={metrics['entropy']:.2f} "
                    f"aim_acc={metrics['aux_acc']*100:4.1f}% kl={metrics['approx_kl']:.4f}",
                    flush=True,
                )

            # Save best.pt by rolling mean_return (once in the full tier stage, or if warmup is 0)
            score = metrics["mean_return"]
            in_full_stage = (frac >= cfg.easy_warmup_frac) or (cfg.easy_warmup_frac <= 0.0)
            if in_full_stage and len(ep_success) >= 40 and score >= best_score:
                best_score = score
                save_checkpoint(
                    out_dir / "best.pt",
                    policy=policy,
                    optimizer=optimizer,
                    cfg=cfg,
                    global_steps=global_steps,
                    update_idx=u,
                    metrics=metrics,
                )

            if u % cfg.save_interval == 0 or u == start_update + total_updates:
                save_checkpoint(
                    out_dir / "latest.pt",
                    policy=policy,
                    optimizer=optimizer,
                    cfg=cfg,
                    global_steps=global_steps,
                    update_idx=u,
                    metrics=metrics,
                )

    summary = {
        "run_dir": str(out_dir),
        "global_steps": global_steps,
        "best_mean_return": round(best_score, 4) if best_score > -1e8 else None,
        "final_metrics": last_metrics,
        "latest_ckpt": str(out_dir / "latest.pt"),
        "best_ckpt": str(out_dir / "best.pt") if (out_dir / "best.pt").exists() else str(out_dir / "latest.pt"),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
