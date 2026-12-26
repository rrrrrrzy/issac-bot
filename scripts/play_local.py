#!/usr/bin/env python3
"""Play The Binding of Isaac: Afterbirth+ locally on macOS using a trained CombatPolicy.

Connects to `mods/issac_bot_local` via `/tmp/issac_bot_bridge` without touching
Steam Cloud saves, Steam config, or Isaac save files.

Examples:
  # 1) Read-only Steam Cloud safety check
  python3 scripts/play_local.py --check-safety

  # 2) Play with a trained M3 checkpoint (full auto floor + hotkeys F6/F7/F8)
  python3 scripts/play_local.py --ckpt runs/m3_ppo_v3/best.pt --mode auto --style steady

  # 3) Combat-only assist (you explore, RL fights combat rooms in speedrun style)
  python3 scripts/play_local.py --ckpt runs/m3_ppo_v3/best.pt --mode combat --style speedrun

  # 4) Verify Lua bridge connectivity without a checkpoint
  python3 scripts/play_local.py --policy heuristic --mode combat
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from local_play.ipc import DEFAULT_IPC_DIR
from local_play.safety import check_local_safety, format_safety_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a trained issac-bot model locally on macOS Afterbirth+ (zero-intrusion Steam Cloud safety)."
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default=None,
        help="Path to trained M2/M3 checkpoint (.pt), e.g. runs/m3_ppo_v3/best.pt",
    )
    parser.add_argument(
        "--policy",
        choices=("rl", "heuristic"),
        default="rl",
        help="Combat policy backend: 'rl' (trained checkpoint) or 'heuristic' (dry-run without .pt)",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "combat", "manual"),
        default="auto",
        help="Initial control mode (switchable live via F6): auto | combat | manual",
    )
    parser.add_argument(
        "--style",
        choices=("steady", "speedrun"),
        default="speedrun",
        help="Initial combat style (switchable live via F7): steady | speedrun (default: speedrun)",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions stochastically instead of deterministic argmax",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "mps", "cuda"),
        default="auto",
        help="PyTorch inference device (default: auto -> cpu on macOS for lowest batch=1 GRU latency)",
    )
    parser.add_argument(
        "--ipc-dir",
        type=str,
        default=str(DEFAULT_IPC_DIR),
        help="Transient IPC directory shared with mods/issac_bot_local (default: /tmp/issac_bot_bridge)",
    )
    parser.add_argument(
        "--check-safety",
        action="store_true",
        help="Run strictly read-only Steam Cloud & mod safety checks and exit",
    )
    parser.add_argument(
        "--allow-online-steam",
        action="store_true",
        help="Proceed even if options.ini shows SteamCloud=1 (use ONLY if you disabled Cloud per-game in Steam UI)",
    )
    parser.add_argument(
        "--log-events",
        type=str,
        default=None,
        help="Optional path to save Arbiter JSONL event log on exit (e.g. runs/local_session.jsonl)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.check_safety:
        report = check_local_safety(require_mod=True)
        print(format_safety_report(report))
        return 0 if report.ready_to_play else 2

    from arbiter import CombatStyle
    from local_play.controller import ControlMode
    from local_play.runner import run_local_session

    return run_local_session(
        ckpt_path=args.ckpt,
        policy_kind=args.policy,
        mode=ControlMode(args.mode),
        style=CombatStyle(args.style),
        deterministic=not args.stochastic,
        device=args.device,
        ipc_dir=args.ipc_dir,
        allow_online_steam=args.allow_online_steam,
        log_events_path=args.log_events,
    )


if __name__ == "__main__":
    raise SystemExit(main())
