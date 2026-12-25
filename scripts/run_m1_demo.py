"""M1 live closed-loop demo & deterministic replay verification on IsaacRL/ABP-v0.

Demonstrates the full M1 acceptance loop on a real headless AB+ engine:
  MACRO (pick door -> navigate) -> enter room -> COMBAT (move x shoot, masked utility heads)
  -> room_cleared -> handoff back to MACRO -> goto_door -> enter next room
plus live intervention primitives (goal, mask, timed takeover) and byte-exact replay
verification on a brand-new engine instance.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
from typing import Any

import gymnasium as gym

from isaac_bridge.isaac_gym import ENV_ID
from isaac_bridge.runtime import launch

from arbiter import (
    Arbiter,
    ArbiterConfig,
    ArbiterMode,
    EventLog,
    MacroAction,
    MaskIntent,
    TakeoverIntent,
    decode_obs,
    save_episode_bundle,
    verify_episode_bundle,
)
from arbiter.stubs import HeuristicCombatPolicy, ScriptedMacroPolicy


def run_demo(
    *,
    game_seed: int,
    max_steps: int,
    out_dir: Path,
    port: int,
    target_clears: int,
    target_rooms: int,
    showcase_interventions: bool,
) -> dict[str, Any]:
    arbiter = Arbiter(ArbiterConfig(combat_stall_timeout_frames=360))
    macro = ScriptedMacroPolicy(door_timeout_frames=240)
    combat = HeuristicCombatPolicy()
    log = EventLog()

    visited_rooms: list[tuple[int, ...]] = []
    cleared_rooms: list[tuple[int, ...]] = []
    takeover_injected = False
    post_clear_entered_next = False
    last_cleared_room: tuple[int, ...] | None = None

    with closing(launch("m1demo", port)) as root, gym.make(
        ENV_ID, instance=root, task="floor", horizon=max(max_steps + 64, 512)
    ) as env:
        obs, info = env.reset(options={"game_seed": game_seed})
        snap = decode_obs(obs)
        arbiter.reset(snap, frame=int(info["frames"]))
        macro.reset()
        combat.reset()
        if snap.room_id:
            visited_rooms.append(snap.room_id)

        # Explicitly assert v1 mask contract via MaskIntent at frame 0
        arbiter.submit_intent(
            MaskIntent(bomb=False, item=False, pill=False, drop=False, id="v1_default_mask"),
            frame=int(info["frames"]),
        )

        for step_num in range(max_steps):
            frame = int(info["frames"])

            # Optional intervention showcase: brief timed takeover (2 steps = 8 frames) once in starting room
            if showcase_interventions and not takeover_injected and step_num == 2:
                arbiter.submit_intent(
                    TakeoverIntent(source="llm", until=f"frame:{frame + 8}", id="m1_takeover_demo"),
                    frame=frame,
                )
                takeover_injected = True

            # Query L2 macro planner when idle in MACRO or escalated
            if arbiter.needs_macro_decision(snap) is not None:
                for intent in macro.plan_intents(snap, arbiter.active_goal, arbiter.escalate_reason):
                    arbiter.submit_intent(intent, frame=frame)

            decision = arbiter.step(
                snap,
                frame=frame,
                combat_fn=combat.act,
                macro_fn=macro.act,
                takeover_fn=lambda _s, _t: MacroAction(move=0, shoot=0),
            )
            log.append(decision, snap)

            # Enforce v1 invariant outside hard takeover: utility heads must remain 0
            if decision.mode != ArbiterMode.TAKEOVER:
                assert decision.heads[2:] == (0, 0, 0, 0), f"utility head leaked: {decision.heads}"

            for ev in decision.events:
                if ev.kind == "room_cleared" and snap.room_id not in cleared_rooms:
                    cleared_rooms.append(snap.room_id)
                    last_cleared_room = snap.room_id
                if ev.kind == "room_changed" and last_cleared_room is not None and snap.room_id != last_cleared_room:
                    post_clear_entered_next = True

            if snap.room_id and snap.room_id not in visited_rooms:
                visited_rooms.append(snap.room_id)

            obs, _reward, term, trunc, info = env.step(decision.action_code)
            next_snap = decode_obs(obs)

            snap = next_snap
            if term or trunc:
                break

            # Stop once Arbiter has processed the room entry after clearing (so goal_completed & mode_changed are logged)
            if (
                len(visited_rooms) >= target_rooms
                and len(cleared_rooms) >= target_clears
                and post_clear_entered_next
            ):
                break

        bundle = save_episode_bundle(
            out_dir,
            env=env,
            log=log,
            game_seed=game_seed,
            metadata={
                "visited_rooms": [list(r) for r in visited_rooms],
                "cleared_rooms": [list(r) for r in cleared_rooms],
                "post_clear_entered_next": post_clear_entered_next,
            },
        )

    # First root has closed. Verify deterministic replay on a brand-new engine instance!
    with closing(launch("m1verify", port + 10)) as fresh_root:
        replay_report = verify_episode_bundle(out_dir, instance=fresh_root, task="floor")

    transitions = log.mode_transitions()
    summary = {
        "game_seed": game_seed,
        "steps": len(log.records),
        "frames": replay_report["frames"],
        "visited_rooms_count": len(visited_rooms),
        "visited_rooms": [list(r) for r in visited_rooms],
        "cleared_rooms_count": len(cleared_rooms),
        "cleared_rooms": [list(r) for r in cleared_rooms],
        "post_clear_entered_next": post_clear_entered_next,
        "mode_transitions": [{"step": s, "from": f, "to": t} for s, f, t in transitions],
        "bundle": {k: str(v) for k, v in bundle.items()},
        "replay": replay_report,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="M1 Arbiter closed-loop demo & deterministic replay check")
    parser.add_argument("--seed", type=int, default=57, help="Game seed")
    parser.add_argument("--max-steps", type=int, default=600, help="Max decision steps")
    parser.add_argument("--port", type=int, default=28400, help="Local bridge base port")
    parser.add_argument("--out-dir", type=str, default="runs/m1_demo", help="Bundle output directory")
    parser.add_argument("--target-clears", type=int, default=1, help="Number of combat rooms to clear")
    parser.add_argument("--target-rooms", type=int, default=3, help="Number of distinct rooms to visit")
    parser.add_argument("--no-showcase", action="store_true", help="Disable synthetic timed takeover showcase")
    args = parser.parse_args()

    summary = run_demo(
        game_seed=args.seed,
        max_steps=args.max_steps,
        out_dir=Path(args.out_dir),
        port=args.port,
        target_clears=args.target_clears,
        target_rooms=args.target_rooms,
        showcase_interventions=not args.no_showcase,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if not (
        summary["cleared_rooms_count"] >= args.target_clears
        and summary["post_clear_entered_next"]
        and summary["replay"]["verified"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
