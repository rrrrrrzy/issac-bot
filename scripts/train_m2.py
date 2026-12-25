"""Train M2 factored-head (move 9 x shoot 5) combat RL policy with GPU PPO."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from combat.anchors import AnchorPool
from combat.ppo import PPOConfig, train_ppo


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M2 PPO combat baseline")
    parser.add_argument("--anchors", type=str, default="runs/m2_anchors/train_anchors.json")
    parser.add_argument("--run-dir", type=str, default="runs/m2_ppo")
    parser.add_argument("--tiers", type=str, default="easy,medium", help="Comma-separated anchor tiers to include")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--chunk-len", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=240)
    parser.add_argument("--total-steps", type=int, default=600_000)
    parser.add_argument("--rotate-every-updates", type=int, default=2)
    parser.add_argument("--easy-warmup-frac", type=float, default=0.30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--aux-aim-coef", type=float, default=0.20)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-chunks", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--port", type=int, default=28600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    pool = AnchorPool.load_manifest(args.anchors)
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    if tiers and tiers != ["all"]:
        pool = pool.filter_tiers(tiers)
    print(f"[train_m2] Loaded training anchors: {pool.summary()}", flush=True)

    cfg = PPOConfig(
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        chunk_len=args.chunk_len,
        horizon=args.horizon,
        total_env_steps=args.total_steps,
        rotate_every_updates=args.rotate_every_updates,
        easy_warmup_frac=args.easy_warmup_frac,
        lr=args.lr,
        ent_coef=args.ent_coef,
        aux_aim_coef=args.aux_aim_coef,
        ppo_epochs=args.ppo_epochs,
        minibatch_chunks=args.minibatch_chunks,
        hidden_dim=args.hidden_dim,
        port=args.port,
        seed=args.seed,
        device=args.device,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    summary = train_ppo(train_pool=pool, run_dir=Path(args.run_dir), cfg=cfg, resume_from=args.resume)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
