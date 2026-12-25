"""Build train & holdout combat-room ABPS anchor pools for M2/M3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from combat.anchors import build_anchor_pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Build disjoint train & holdout combat room anchor pools")
    parser.add_argument("--out-dir", type=str, default="runs/m2_anchors", help="Output directory")
    parser.add_argument("--train-seed-start", type=int, default=100, help="Start seed for training anchors")
    parser.add_argument("--train-seeds", type=int, default=48, help="Number of floor seeds to scan for train")
    parser.add_argument("--eval-seed-start", type=int, default=5000, help="Start seed for holdout eval anchors")
    parser.add_argument("--eval-seeds", type=int, default=20, help="Number of floor seeds to scan for holdout eval")
    parser.add_argument("--workers", type=int, default=8, help="Parallel AB+ worker processes")
    parser.add_argument("--max-rooms-per-seed", type=int, default=2, help="Max combat rooms collected per seed")
    parser.add_argument("--max-steps-per-seed", type=int, default=260, help="Max floor exploration steps per seed")
    parser.add_argument("--port", type=int, default=28500, help="Base local bridge port")
    parser.add_argument("--include-boss", action="store_true", help="Include Boss/Miniboss rooms in pool")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    train_seeds = list(range(args.train_seed_start, args.train_seed_start + args.train_seeds))
    eval_seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_seeds))

    if set(train_seeds) & set(eval_seeds):
        raise ValueError("train and eval seed ranges must be strictly disjoint")

    print(f"[build_m2_anchors] Collecting train anchors from {len(train_seeds)} seeds ({args.workers} workers)...", flush=True)
    train_pool = build_anchor_pool(
        seeds=train_seeds,
        out_dir=out_dir,
        split_name="train",
        n_workers=args.workers,
        base_port=args.port,
        max_rooms_per_seed=args.max_rooms_per_seed,
        max_steps_per_seed=args.max_steps_per_seed,
        include_boss=args.include_boss,
    )
    print("[build_m2_anchors] train:", json.dumps(train_pool.summary(), ensure_ascii=False), flush=True)

    print(f"[build_m2_anchors] Collecting holdout eval anchors from {len(eval_seeds)} seeds ({args.workers} workers)...", flush=True)
    eval_pool = build_anchor_pool(
        seeds=eval_seeds,
        out_dir=out_dir,
        split_name="eval",
        n_workers=args.workers,
        base_port=args.port + 64,
        max_rooms_per_seed=args.max_rooms_per_seed,
        max_steps_per_seed=args.max_steps_per_seed,
        include_boss=args.include_boss,
    )
    print("[build_m2_anchors] eval:", json.dumps(eval_pool.summary(), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
