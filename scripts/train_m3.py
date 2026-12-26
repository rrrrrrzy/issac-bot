"""Train M3 Full-Room Goal-Conditioned (clear / goto_cell / hold) RL policy on real AB+ rooms
(normal 1x1, large 2x1/1x2/2x2, Basement Bosses, Minibosses, and cleared obstacle rooms)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from combat.goals import GoalRewardConfig
from combat.ppo_m3 import M3PPOConfig, parse_boss_hp_curriculum, train_m3_ppo
from combat.room_catalog import RoomCatalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M3 Full-Room Goal-Conditioned PPO on real AB+ rooms")
    parser.add_argument("--catalog", type=str, default="runs/m3_catalog/rooms_catalog.json")
    parser.add_argument("--run-dir", type=str, default="runs/m3_ppo")
    parser.add_argument("--init-from", type=str, default="none", help="Optional warm-start checkpoint (weights only)")
    parser.add_argument("--resume", type=str, default=None, help="Resume full M3 checkpoint (weights + optimizer)")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--chunk-len", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=720)
    parser.add_argument("--total-steps", type=int, default=1_200_000)
    parser.add_argument("--rotate-every-updates", type=int, default=2)
    parser.add_argument(
        "--boss-hp-curriculum",
        type=str,
        default="0.0:1.0",
        help="Stepped Boss/Miniboss HP curriculum, e.g. '0.0:0.25,0.25:0.55,0.55:1.0'",
    )
    parser.add_argument("--w-normal-1x1", type=float, default=0.10)
    parser.add_argument("--w-normal-large", type=float, default=0.12)
    parser.add_argument("--w-normal-narrow", type=float, default=0.06)
    parser.add_argument("--w-normal-lshape", type=float, default=0.06)
    parser.add_argument("--w-normal-crowded", type=float, default=0.14)
    parser.add_argument("--w-normal-obstacle", type=float, default=0.10)
    parser.add_argument("--w-normal-fire", type=float, default=0.08)
    parser.add_argument("--w-boss", type=float, default=0.18)
    parser.add_argument("--w-miniboss", type=float, default=0.10)
    parser.add_argument("--w-cleared", type=float, default=0.06)
    parser.add_argument("--stats-rand-prob", type=float, default=0.35, help="Probability of randomizing base stats via AbpSetStats")
    parser.add_argument("--low-hp-start-prob", type=float, default=0.20, help="Probability of low-HP (2..5 half-hearts) start in normal rooms")
    parser.add_argument(
        "--unified-style",
        action="store_true",
        help="Train one unified balanced combat strategy across both steady/speedrun goal bits (zero micro-penalties)",
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-final", type=float, default=3e-5)
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--ent-coef-final", type=float, default=0.003)
    parser.add_argument("--aux-aim-coef", type=float, default=0.08)
    parser.add_argument("--aux-nav-coef", type=float, default=0.25)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-chunks", type=int, default=32)
    parser.add_argument("--arch-version", type=str, default="v2", choices=("v1", "v2"))
    parser.add_argument("--rnn-type", type=str, default="lstm", choices=("gru", "lstm"))
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--entity-dim", type=int, default=160)
    parser.add_argument("--n-entity-layers", type=int, default=2)
    parser.add_argument("--n-attn-heads", type=int, default=8)
    parser.add_argument("--n-queries", type=int, default=8)
    parser.add_argument("--port", type=int, default=28620)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log-interval", type=int, default=5)
    parser.add_argument("--save-interval", type=int, default=25)
    args = parser.parse_args()

    full_catalog = RoomCatalog.load(args.catalog)
    train_catalog = full_catalog.filter_split("train")
    print(f"[train_m3] Loaded train catalog: {train_catalog.summary()}", flush=True)

    init_from = args.init_from if (args.init_from and args.init_from.lower() != "none" and not args.resume) else None
    goal_cfg = (
        GoalRewardConfig(
            base_extra_hurt_penalty=0.25,
            steady_extra_hurt_penalty=0.0,
            speedrun_clear_step_penalty=0.010,
            steady_clear_step_penalty=0.010,
            speedrun_boss_step_penalty=0.005,
            speedrun_damage_bonus_scale=1.60,
            steady_damage_bonus_scale=1.60,
            speedrun_fast_clear_bonus=0.50,
            speedrun_fast_ref_steps=110,
            speedrun_no_hit_clear_bonus=0.90,
            steady_no_hit_clear_bonus=0.90,
            steady_low_hit_clear_bonus=0.35,
        )
        if args.unified_style
        else GoalRewardConfig()
    )
    cfg = M3PPOConfig(
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        chunk_len=args.chunk_len,
        horizon=args.horizon,
        total_env_steps=args.total_steps,
        rotate_every_updates=args.rotate_every_updates,
        category_weights={
            "normal_1x1": args.w_normal_1x1,
            "normal_large": args.w_normal_large,
            "normal_narrow": args.w_normal_narrow,
            "normal_lshape": args.w_normal_lshape,
            "normal_crowded": args.w_normal_crowded,
            "normal_obstacle": args.w_normal_obstacle,
            "normal_fire": args.w_normal_fire,
            "boss": args.w_boss,
            "miniboss": args.w_miniboss,
            "cleared_obstacle": args.w_cleared,
        },
        boss_hp_curriculum=parse_boss_hp_curriculum(args.boss_hp_curriculum),
        stats_rand_prob=args.stats_rand_prob,
        low_hp_start_prob=args.low_hp_start_prob,
        lr=args.lr,
        lr_final=args.lr_final,
        ent_coef=args.ent_coef,
        ent_coef_final=args.ent_coef_final,
        aux_aim_coef=args.aux_aim_coef,
        aux_nav_coef=args.aux_nav_coef,
        ppo_epochs=args.ppo_epochs,
        minibatch_chunks=args.minibatch_chunks,
        arch_version=args.arch_version,
        rnn_type=args.rnn_type,
        hidden_dim=args.hidden_dim,
        entity_dim=args.entity_dim,
        n_entity_layers=args.n_entity_layers,
        n_attn_heads=args.n_attn_heads,
        n_queries=args.n_queries,
        goal_cfg=goal_cfg,
        port=args.port,
        seed=args.seed,
        device=args.device,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )
    summary = train_m3_ppo(
        train_catalog=train_catalog,
        run_dir=Path(args.run_dir),
        cfg=cfg,
        init_from=init_from,
        resume_from=args.resume,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
