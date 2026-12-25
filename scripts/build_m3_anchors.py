"""Build disjoint train & holdout cleared-room open-door ABPS anchors for M3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from combat.anchors import build_cleared_anchor_pool


def main() -> None:
    parser = argparse.ArgumentParser(description="Build disjoint train & holdout cleared-room anchors for M3")
    parser.add_argument("--out-dir", type=str, default="runs/m3_anchors")
    parser.add_argument("--train-seed-start", type=int, default=100)
    parser.add_argument("--train-seeds", type=int, default=58)
    parser.add_argument("--eval-seed-start", type=int, default=5000)
    parser.add_argument("--eval-seeds", type=int, default=23)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-rooms-per-seed", type=int, default=2)
    parser.add_argument("--max-steps-per-seed", type=int, default=260)
    parser.add_argument("--min-open-doors", type=int, default=2)
    parser.add_argument("--port", type=int, default=28560)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    train_seeds = list(range(args.train_seed_start, args.train_seed_start + args.train_seeds))
    eval_seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_seeds))
    if set(train_seeds) & set(eval_seeds):
        raise ValueError("train and eval seed ranges must be strictly disjoint")

    print(
        f"[build_m3_anchors] Collecting cleared train anchors from {len(train_seeds)} seeds "
        f"({args.workers} workers, min_open_doors={args.min_open_doors})...",
        flush=True,
    )
    train_pool = build_cleared_anchor_pool(
        seeds=train_seeds,
        out_dir=out_dir,
        split_name="train_cleared",
        n_workers=args.workers,
        base_port=args.port,
        max_rooms_per_seed=args.max_rooms_per_seed,
        max_steps_per_seed=args.max_steps_per_seed,
        min_open_doors=args.min_open_doors,
        include_start_room=True,
    )
    print("[build_m3_anchors] train_cleared:", json.dumps(train_pool.summary(), ensure_ascii=False), flush=True)

    print(
        f"[build_m3_anchors] Collecting cleared eval anchors from {len(eval_seeds)} seeds "
        f"({args.workers} workers, min_open_doors={args.min_open_doors})...",
        flush=True,
    )
    eval_pool = build_cleared_anchor_pool(
        seeds=eval_seeds,
        out_dir=out_dir,
        split_name="eval_cleared",
        n_workers=args.workers,
        base_port=args.port + 64,
        max_rooms_per_seed=args.max_rooms_per_seed,
        max_steps_per_seed=args.max_steps_per_seed,
        min_open_doors=args.min_open_doors,
        include_start_room=True,
    )
    print("[build_m3_anchors] eval_cleared:", json.dumps(eval_pool.summary(), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
