"""Build unified train/eval RoomCatalog from real AB+ normal (1x1 + large), Boss, and Miniboss rooms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from combat.room_catalog import build_real_room_catalog


def main() -> None:
    parser = argparse.ArgumentParser(description="Build M3 real AB+ room catalog (normal, large, boss, miniboss)")
    parser.add_argument(
        "--basement-rooms",
        type=str,
        default="vendor/AIsaac/abplus_gym/catalog/abplus_basement1_rooms.json",
    )
    parser.add_argument(
        "--basement-boss-pool",
        type=str,
        default="vendor/AIsaac/abplus_gym/catalog/abplus_basement1_boss_pool.json",
    )
    parser.add_argument("--out", type=str, default="runs/m3_catalog/rooms_catalog.json")
    parser.add_argument("--eval-frac", type=float, default=0.20)
    parser.add_argument("--port", type=int, default=28910)
    parser.add_argument("--skip-miniboss-probe", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    print("[build_m3_catalog] Building real AB+ room catalog (normal 1x1 + large + Boss + Miniboss)...", flush=True)
    catalog = build_real_room_catalog(
        basement_rooms_json=Path(args.basement_rooms),
        basement_boss_pool_json=Path(args.basement_boss_pool),
        out_path=Path(args.out),
        eval_frac=args.eval_frac,
        probe_miniboss=not args.skip_miniboss_probe,
        probe_port=args.port,
        seed=args.seed,
    )
    print("[build_m3_catalog] Summary:", json.dumps(catalog.summary(), indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
