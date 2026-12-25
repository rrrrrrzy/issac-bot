"""Evaluate M2 trained RL policy vs Heuristic & Random on holdout rooms + M1 Arbiter loop."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from combat.anchors import AnchorPool
from combat.eval import evaluate_arbiter_floor_integration, evaluate_policy_on_pool
from combat.ppo import load_policy_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate M2 RL combat baseline on holdout rooms + M1 Arbiter")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained PPO checkpoint (.pt)")
    parser.add_argument("--anchors", type=str, default="runs/m2_anchors/eval_anchors.json")
    parser.add_argument("--tiers", type=str, default="easy,medium")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=240)
    parser.add_argument("--port", type=int, default=28700)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=str, default="runs/m2_ppo/eval_report.json")
    parser.add_argument("--arbiter-seed", type=int, default=57)
    parser.add_argument("--arbiter-bundle-dir", type=str, default="runs/m2_ppo/arbiter_demo")
    parser.add_argument("--skip-baselines", action="store_true")
    args = parser.parse_args()

    pool = AnchorPool.load_manifest(args.anchors)
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    if tiers and tiers != ["all"]:
        pool = pool.filter_tiers(tiers)
    print(f"[eval_m2] Holdout pool: {pool.summary()}", flush=True)

    policy, ckpt_meta = load_policy_checkpoint(args.ckpt, device=args.device)
    results: dict[str, object] = {
        "ckpt": str(Path(args.ckpt).resolve()),
        "global_steps": ckpt_meta.get("global_steps"),
        "pool": pool.summary(),
        "policies": {},
    }

    modes = ["rl_greedy", "rl_sample"]
    if not args.skip_baselines:
        modes.extend(["heuristic", "random"])

    for idx, mode in enumerate(modes):
        print(f"[eval_m2] Evaluating {mode}...", flush=True)
        res = evaluate_policy_on_pool(
            pool=pool,
            mode=mode,
            policy=policy if mode.startswith("rl") else None,
            device=args.device,
            num_workers=args.workers,
            horizon=args.horizon,
            port=args.port + idx * 16,
        )
        results["policies"][mode] = res["summary"]  # type: ignore[index]
        print(f"[eval_m2] {mode}: {json.dumps(res['summary'], ensure_ascii=False)}", flush=True)

    print(f"[eval_m2] Running M1 Arbiter floor integration + replay verification (seed={args.arbiter_seed})...", flush=True)
    arb_res = evaluate_arbiter_floor_integration(
        ckpt_path=args.ckpt,
        out_dir=args.arbiter_bundle_dir,
        game_seed=args.arbiter_seed,
        port=args.port + 80,
        device=args.device,
        deterministic=True,
    )
    results["arbiter_integration"] = arb_res
    print("[eval_m2] arbiter_integration:", json.dumps(arb_res, indent=2, ensure_ascii=False), flush=True)

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval_m2] Saved evaluation report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
