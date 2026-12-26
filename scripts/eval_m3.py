"""Evaluate M3 Full-Room policy on unseen holdout normal, large, Boss, and Miniboss rooms
+ GOTO_CELL + HOLD + mid-episode switching + enemy sensitivity + M1 Arbiter replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from arbiter import CombatStyle
from combat.eval_m3 import (
    evaluate_arbiter_m3_intervention,
    evaluate_clear_rooms,
    evaluate_enemy_type_sensitivity,
    evaluate_floor_survival,
    evaluate_goto_cell_rooms,
    evaluate_hold_rooms,
    evaluate_mid_switch_cell_to_cell_rooms,
    evaluate_obstacle_and_fire_probes,
)
from combat.ppo import load_policy_checkpoint
from combat.room_catalog import RoomCatalog


def _strip_records(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k != "records"}


def _subsample(items: list[Any], limit: int) -> list[Any]:
    if limit <= 0 or len(items) <= limit:
        return list(items)
    step = len(items) / float(limit)
    return [items[int(i * step)] for i in range(limit)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate M3 Full-Room policy on unseen real AB+ rooms")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--catalog", type=str, default="runs/m3_catalog/rooms_catalog.json")
    parser.add_argument("--max-per-category", type=int, default=24, help="Max holdout rooms per category (0=all)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--port", type=int, default=28700)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--arbiter-seed", type=int, default=57)
    parser.add_argument("--floor-seeds", type=str, default="101,102,103,104,105,106", help="Comma-separated seeds for continuous no-heal floor survival eval (empty to skip)")
    parser.add_argument("--arbiter-bundle-dir", type=str, default="runs/m3_ppo/arbiter_demo")
    parser.add_argument("--out", type=str, default="runs/m3_ppo/eval_report.json")
    args = parser.parse_args()

    eval_cat = RoomCatalog.load(args.catalog).filter_split("eval")
    print(f"[eval_m3] Unseen holdout catalog: {eval_cat.summary()}", flush=True)

    policy, ckpt_meta = load_policy_checkpoint(args.ckpt, device=args.device)
    det = not args.stochastic

    norm_1x1 = _subsample(eval_cat.by_category.get("normal_1x1", []), args.max_per_category)
    norm_large = _subsample(eval_cat.by_category.get("normal_large", []), args.max_per_category)
    bosses = _subsample(eval_cat.by_category.get("boss", []), args.max_per_category)
    minibosses = _subsample(eval_cat.by_category.get("miniboss", []), args.max_per_category)
    combat_mix = norm_1x1[:12] + norm_large[:12]

    report: dict[str, Any] = {
        "ckpt": str(Path(args.ckpt).resolve()),
        "global_steps": ckpt_meta.get("global_steps"),
        "deterministic": det,
        "holdout_catalog": eval_cat.summary(),
    }

    print("[eval_m3] 1/6 Combat CLEAR (steady vs speedrun) across unseen normal_1x1, normal_large, boss, miniboss...", flush=True)
    port_cursor = args.port
    for tag, subset, hor in [
        ("clear_normal_1x1", norm_1x1, 240),
        ("clear_normal_large", norm_large, 300),
        ("clear_boss", bosses, 720),
        ("clear_miniboss", minibosses, 540),
    ]:
        report[tag] = {}
        for st in (CombatStyle.STEADY, CombatStyle.SPEEDRUN):
            res = evaluate_clear_rooms(
                rooms=subset, policy=policy, style=st, device=args.device, deterministic=det,
                num_workers=args.workers, horizon=hor, port=port_cursor,
            )
            port_cursor += 16
            report[tag][st.value] = _strip_records(res)
            print(
                f"  {tag}[{st.value:8s}] (n={res.get('episodes', 0)}): clear={res.get('clear_rate', 0)*100:.1f}% "
                f"no_hit={res.get('no_hit_clear_rate', 0)*100:.1f}% hurt={res.get('mean_hurt', 0):.2f} "
                f"steps={res.get('clear_steps_mean')}",
                flush=True,
            )

    print("[eval_m3] 2/6 GOTO_CELL on unseen combat rooms + cleared large-obstacle rooms...", flush=True)
    gc_cb = evaluate_goto_cell_rooms(
        rooms=combat_mix, policy=policy, cleared_scene=False, device=args.device,
        deterministic=det, num_workers=args.workers, port=args.port + 80,
    )
    gc_lg = evaluate_goto_cell_rooms(
        rooms=norm_large, policy=policy, cleared_scene=True, device=args.device,
        deterministic=det, num_workers=args.workers, port=args.port + 96, seed_base=25000,
    )
    report["goto_cell_combat"] = _strip_records(gc_cb)
    report["goto_cell_large_cleared"] = _strip_records(gc_lg)
    print(f"  goto_cell_combat: arrival={gc_cb['arrival_rate']*100:.1f}% steps={gc_cb['mean_arrival_steps']} hurt={gc_cb['mean_hurt']:.2f}", flush=True)
    print(f"  goto_cell_large_cleared: arrival={gc_lg['arrival_rate']*100:.1f}% steps={gc_lg['mean_arrival_steps']}", flush=True)

    print("[eval_m3] 3/6 HOLD on unseen combat rooms...", flush=True)
    hld = evaluate_hold_rooms(
        rooms=combat_mix, policy=policy, device=args.device, deterministic=det,
        num_workers=args.workers, port=args.port + 112,
    )
    report["hold_combat"] = _strip_records(hld)
    print(f"  hold_combat: success={hld['success_rate']*100:.1f}% zone_frac={hld['mean_zone_frac']*100:.1f}% hurt={hld['mean_hurt']:.2f}", flush=True)

    print("[eval_m3] 4/6 Mid-episode switch (cell -> opposite cell) on unseen rooms...", flush=True)
    sw = evaluate_mid_switch_cell_to_cell_rooms(
        rooms=combat_mix, policy=policy, device=args.device, deterministic=det,
        num_workers=args.workers, port=args.port + 128,
    )
    report["switch_cell_to_cell"] = _strip_records(sw)
    print(f"  switch_cell_to_cell: turn_resp={sw['turn_response_rate']*100:.1f}% arrival={sw['new_goal_arrival_rate']*100:.1f}%", flush=True)

    print("[eval_m3] 5/7 Counterfactual enemy-type / obstacle LOS / adjacent fire probes...", flush=True)
    sens = evaluate_enemy_type_sensitivity(policy, device=args.device)
    obs_fire = evaluate_obstacle_and_fire_probes(policy, device=args.device)
    report["enemy_sensitivity"] = sens
    report["obstacle_and_fire_probes"] = obs_fire
    print("  enemy_sensitivity:", json.dumps(sens["pair_total_variation"], ensure_ascii=False), flush=True)
    print("  obstacle_and_fire_probes:", json.dumps(obs_fire, ensure_ascii=False), flush=True)

    print(f"[eval_m3] 6/7 M1 Arbiter floor intervention + replay verification (seed={args.arbiter_seed})...", flush=True)
    arb = evaluate_arbiter_m3_intervention(
        ckpt_path=args.ckpt, out_dir=args.arbiter_bundle_dir, game_seed=args.arbiter_seed,
        port=args.port + 160, device=args.device, deterministic=det,
    )
    report["arbiter_intervention"] = arb
    print("  arbiter_intervention:", json.dumps(arb, indent=2, ensure_ascii=False), flush=True)

    floor_seed_list = [int(s.strip()) for s in args.floor_seeds.split(",") if s.strip()]
    if floor_seed_list:
        print(f"[eval_m3] 7/7 Continuous no-heal floor survival (seeds={floor_seed_list})...", flush=True)
        report["floor_survival"] = {}
        for idx, st in enumerate((CombatStyle.STEADY, CombatStyle.SPEEDRUN)):
            flr = evaluate_floor_survival(
                ckpt_path=args.ckpt,
                game_seeds=floor_seed_list,
                style=st,
                port=args.port + 185 + idx * 12,
                device=args.device,
                deterministic=det,
            )
            report["floor_survival"][st.value] = _strip_records(flr)
            print(
                f"  floor_survival[{st.value:8s}]: cleared={flr['mean_rooms_cleared']:.2f} "
                f"visited={flr['mean_rooms_visited']:.2f} surv={flr['survival_rate']*100:.1f}% "
                f"hurt/clr={flr['mean_hurt_per_cleared_room']:.2f} "
                f"boss_reach={flr['boss_reached_rate']*100:.1f}% boss_clr={flr['boss_cleared_rate']*100:.1f}%",
                flush=True,
            )

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval_m3] Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
