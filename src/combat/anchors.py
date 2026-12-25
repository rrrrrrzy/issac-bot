"""Combat room anchor pool builder & loader for M2/M3 curriculum training and holdout eval.

Each anchor is a verified ABPS v1 tape snapshot captured immediately after entering
an uncleared combat room at full health (with enemies spawned and visible).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass
import json
import multiprocessing as mp
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym

from isaac_bridge.isaac_gym import ENV_ID
from isaac_bridge.runtime import launch

from arbiter import Arbiter, ArbiterConfig, RoomType, decode_obs
from arbiter.stubs import HeuristicCombatPolicy, ScriptedMacroPolicy


@dataclass(frozen=True)
class RoomAnchor:
    """Metadata and tape path for one deterministic combat-room starting anchor."""

    anchor_id: str
    seed: int
    room_id: tuple[int, ...]
    enemy_count: int
    enemy_types: tuple[int, ...]
    is_boss: bool
    grid_w: int
    grid_h: int
    tier: str  # "easy" | "medium" | "hard"
    tape_path: Path

    def load_bytes(self) -> bytes:
        return self.tape_path.read_bytes()

    def to_dict(self, base_dir: Path) -> dict[str, Any]:
        rel = str(self.tape_path.relative_to(base_dir))
        return {
            "anchor_id": self.anchor_id,
            "seed": self.seed,
            "room_id": list(self.room_id),
            "enemy_count": self.enemy_count,
            "enemy_types": list(self.enemy_types),
            "is_boss": self.is_boss,
            "grid_w": self.grid_w,
            "grid_h": self.grid_h,
            "tier": self.tier,
            "tape_file": rel,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any], base_dir: Path) -> "RoomAnchor":
        return cls(
            anchor_id=str(raw["anchor_id"]),
            seed=int(raw["seed"]),
            room_id=tuple(int(x) for x in raw["room_id"]),
            enemy_count=int(raw["enemy_count"]),
            enemy_types=tuple(int(x) for x in raw.get("enemy_types", ())),
            is_boss=bool(raw["is_boss"]),
            grid_w=int(raw["grid_w"]),
            grid_h=int(raw["grid_h"]),
            tier=str(raw["tier"]),
            tape_path=(base_dir / str(raw["tape_file"])).resolve(),
        )


def classify_tier(enemy_count: int, is_boss: bool) -> str:
    if is_boss or enemy_count >= 7:
        return "hard"
    if enemy_count <= 3:
        return "easy"
    return "medium"


class AnchorPool:
    """In-memory collection of cached combat room anchors with curriculum filtering."""

    def __init__(self, anchors: Sequence[RoomAnchor]) -> None:
        self.anchors: list[RoomAnchor] = list(anchors)
        self._bytes_cache: dict[str, bytes] = {}

    def __len__(self) -> int:
        return len(self.anchors)

    def filter_tiers(self, tiers: Sequence[str] | None) -> "AnchorPool":
        if not tiers:
            return AnchorPool(self.anchors)
        allowed = set(tiers)
        return AnchorPool([a for a in self.anchors if a.tier in allowed])

    def get_bytes(self, anchor: RoomAnchor) -> bytes:
        data = self._bytes_cache.get(anchor.anchor_id)
        if data is None:
            data = anchor.load_bytes()
            self._bytes_cache[anchor.anchor_id] = data
        return data

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0}
        for a in self.anchors:
            counts[a.tier] = counts.get(a.tier, 0) + 1
        return {
            "total": len(self.anchors),
            "tiers": counts,
            "seeds": len({a.seed for a in self.anchors}),
        }

    def save_manifest(self, manifest_path: str | Path) -> Path:
        p = Path(manifest_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary(),
            "anchors": [a.to_dict(p.parent) for a in self.anchors],
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load_manifest(cls, manifest_path: str | Path) -> "AnchorPool":
        p = Path(manifest_path).resolve()
        payload = json.loads(p.read_text(encoding="utf-8"))
        anchors = [RoomAnchor.from_dict(item, p.parent) for item in payload["anchors"]]
        return cls(anchors)


def _collect_worker_shard(
    worker_id: int,
    seeds: list[int],
    tapes_dir: str,
    base_port: int,
    max_rooms_per_seed: int,
    max_steps_per_seed: int,
    include_boss: bool,
) -> list[dict[str, Any]]:
    """Worker process that explores Basement 1 rooms and saves full-HP combat entry snapshots."""
    out_dir = Path(tapes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []

    arbiter = Arbiter(ArbiterConfig(combat_stall_timeout_frames=320))
    macro = ScriptedMacroPolicy(door_timeout_frames=200)
    combat = HeuristicCombatPolicy()

    with closing(launch(f"anc{worker_id}", base_port + worker_id)) as root, gym.make(
        ENV_ID, instance=root, task="floor", horizon=max(max_steps_per_seed + 32, 320)
    ) as env:
        for seed in seeds:
            try:
                obs, info = env.reset(options={"game_seed": int(seed)})
            except Exception:
                continue
            snap = decode_obs(obs)
            arbiter.reset(snap, frame=int(info["frames"]))
            macro.reset()
            combat.reset()
            seen_rooms: set[tuple[int, ...]] = {snap.room_id} if snap.room_id else set()
            saved_this_seed = 0

            for _ in range(max_steps_per_seed):
                if saved_this_seed >= max_rooms_per_seed:
                    break
                frame = int(info["frames"])
                if arbiter.needs_macro_decision(snap) is not None:
                    for intent in macro.plan_intents(snap, arbiter.active_goal, arbiter.escalate_reason):
                        arbiter.submit_intent(intent, frame=frame)
                decision = arbiter.step(snap, frame=frame, combat_fn=combat.act, macro_fn=macro.act)
                obs, _, term, trunc, info = env.step(decision.action_code)
                if term or trunc:
                    break
                next_snap = decode_obs(obs)
                if next_snap.dead or next_snap.player is None:
                    break

                # Entered a brand-new uncleared combat room!
                if (
                    next_snap.room_id
                    and next_snap.room_id not in seen_rooms
                    and not next_snap.room_clear
                ):
                    seen_rooms.add(next_snap.room_id)
                    p = next_snap.player
                    is_allowed_type = p.room_type == int(RoomType.DEFAULT) or (
                        include_boss and p.room_type in (int(RoomType.BOSS), int(RoomType.MINIBOSS))
                    )
                    # Allow up to 2 settle steps (no-op) so enemies finish spawn frame while staying unhurt
                    settle_snap = next_snap
                    settle_term = False
                    for _s in range(2):
                        if len(settle_snap.active_enemies) > 0 or settle_snap.room_clear or settle_snap.dead:
                            break
                        obs, _, term, trunc, info = env.step(0)
                        if term or trunc:
                            settle_term = True
                            break
                        settle_snap = decode_obs(obs)
                    if settle_term or settle_snap.dead or settle_snap.player is None:
                        break
                    next_snap = settle_snap
                    p = next_snap.player

                    if (
                        is_allowed_type
                        and not next_snap.room_clear
                        and len(next_snap.active_enemies) >= 1
                        and p.hearts >= p.max_hearts - 0.1
                    ):
                        is_boss = any(e.is_boss for e in next_snap.active_enemies) or (
                            p.room_type == int(RoomType.BOSS)
                        )
                        if is_boss and not include_boss:
                            snap = next_snap
                            continue
                        n_en = len(next_snap.active_enemies)
                        tier = classify_tier(n_en, is_boss)
                        rid_str = "_".join(str(x) for x in next_snap.room_id)
                        anchor_id = f"s{seed}_r{rid_str}"
                        tape_path = out_dir / f"{anchor_id}.abps"
                        env.unwrapped.save_state(tape_path)
                        collected.append(
                            {
                                "anchor_id": anchor_id,
                                "seed": int(seed),
                                "room_id": list(next_snap.room_id),
                                "enemy_count": n_en,
                                "enemy_types": sorted({e.entity_type for e in next_snap.active_enemies}),
                                "is_boss": is_boss,
                                "grid_w": next_snap.grid_w,
                                "grid_h": next_snap.grid_h,
                                "tier": tier,
                                "tape_path": str(tape_path),
                            }
                        )
                        saved_this_seed += 1
                snap = next_snap

    return collected


def build_anchor_pool(
    *,
    seeds: Sequence[int],
    out_dir: str | Path,
    split_name: str,
    n_workers: int = 4,
    base_port: int = 28500,
    max_rooms_per_seed: int = 2,
    max_steps_per_seed: int = 260,
    include_boss: bool = False,
) -> AnchorPool:
    """Collect a parallel set of combat room ABPS anchors across `seeds` and save manifest."""
    root_dir = Path(out_dir).resolve()
    tapes_dir = root_dir / f"{split_name}_tapes"
    tapes_dir.mkdir(parents=True, exist_ok=True)

    seed_list = [int(s) for s in seeds]
    n_workers = max(1, min(int(n_workers), len(seed_list)))
    shards: list[list[int]] = [seed_list[i::n_workers] for i in range(n_workers)]

    raw_items: list[dict[str, Any]] = []
    if n_workers == 1:
        raw_items.extend(
            _collect_worker_shard(
                0, shards[0], str(tapes_dir), base_port, max_rooms_per_seed, max_steps_per_seed, include_boss
            )
        )
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = [
                ex.submit(
                    _collect_worker_shard,
                    wid,
                    shard,
                    str(tapes_dir),
                    base_port,
                    max_rooms_per_seed,
                    max_steps_per_seed,
                    include_boss,
                )
                for wid, shard in enumerate(shards)
            ]
            for fut in as_completed(futs):
                raw_items.extend(fut.result())

    raw_items.sort(key=lambda x: (x["seed"], x["anchor_id"]))
    anchors = [
        RoomAnchor(
            anchor_id=item["anchor_id"],
            seed=item["seed"],
            room_id=tuple(item["room_id"]),
            enemy_count=item["enemy_count"],
            enemy_types=tuple(item["enemy_types"]),
            is_boss=item["is_boss"],
            grid_w=item["grid_w"],
            grid_h=item["grid_h"],
            tier=item["tier"],
            tape_path=Path(item["tape_path"]).resolve(),
        )
        for item in raw_items
    ]
    pool = AnchorPool(anchors)
    pool.save_manifest(root_dir / f"{split_name}_anchors.json")
    return pool


def _collect_cleared_worker_shard(
    worker_id: int,
    seeds: list[int],
    tapes_dir: str,
    base_port: int,
    max_rooms_per_seed: int,
    max_steps_per_seed: int,
    min_open_doors: int,
    include_start_room: bool,
) -> list[dict[str, Any]]:
    """Worker that collects cleared rooms with >= min_open_doors open doors for M3 GOTO_DOOR/GOTO_CELL."""
    out_dir = Path(tapes_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    collected: list[dict[str, Any]] = []

    arbiter = Arbiter(ArbiterConfig(combat_stall_timeout_frames=320))
    macro = ScriptedMacroPolicy(door_timeout_frames=200)
    combat = HeuristicCombatPolicy()

    with closing(launch(f"clr{worker_id}", base_port + worker_id)) as root, gym.make(
        ENV_ID, instance=root, task="floor", horizon=max(max_steps_per_seed + 32, 360)
    ) as env:
        for seed in seeds:
            try:
                obs, info = env.reset(options={"game_seed": int(seed)})
            except Exception:
                continue
            snap = decode_obs(obs)
            if snap.dead or snap.player is None:
                continue
            arbiter.reset(snap, frame=int(info["frames"]))
            macro.reset()
            combat.reset()
            saved_rooms: set[tuple[int, ...]] = set()
            saved_this_seed = 0

            # Optionally save start room (guaranteed clear, typically 2-4 open doors)
            if (
                include_start_room
                and snap.room_id
                and snap.room_clear
                and len(snap.open_doors) >= min_open_doors
                and saved_this_seed < max_rooms_per_seed
            ):
                rid_str = "_".join(str(x) for x in snap.room_id)
                anchor_id = f"s{seed}_clr_r{rid_str}"
                tape_path = out_dir / f"{anchor_id}.abps"
                env.unwrapped.save_state(tape_path)
                collected.append(
                    {
                        "anchor_id": anchor_id,
                        "seed": int(seed),
                        "room_id": list(snap.room_id),
                        "enemy_count": 0,
                        "enemy_types": [],
                        "is_boss": False,
                        "grid_w": snap.grid_w,
                        "grid_h": snap.grid_h,
                        "tier": "cleared",
                        "tape_path": str(tape_path),
                    }
                )
                saved_rooms.add(snap.room_id)
                saved_this_seed += 1

            # Also explore and clear combat rooms so we get cleared rooms WITH rocks/pits/obstacles
            for _ in range(max_steps_per_seed):
                if saved_this_seed >= max_rooms_per_seed:
                    break
                frame = int(info["frames"])
                if arbiter.needs_macro_decision(snap) is not None:
                    for intent in macro.plan_intents(snap, arbiter.active_goal, arbiter.escalate_reason):
                        arbiter.submit_intent(intent, frame=frame)
                decision = arbiter.step(snap, frame=frame, combat_fn=combat.act, macro_fn=macro.act)
                obs, _, term, trunc, info = env.step(decision.action_code)
                if term or trunc:
                    break
                next_snap = decode_obs(obs)
                if next_snap.dead or next_snap.player is None:
                    break

                # Capture newly cleared combat rooms (with >= min_open_doors open doors)
                if (
                    next_snap.room_id
                    and next_snap.room_id not in saved_rooms
                    and next_snap.room_clear
                    and len(next_snap.active_enemies) == 0
                    and len(next_snap.open_doors) >= min_open_doors
                    and next_snap.player.room_type == int(RoomType.DEFAULT)
                ):
                    rid_str = "_".join(str(x) for x in next_snap.room_id)
                    anchor_id = f"s{seed}_clr_r{rid_str}"
                    tape_path = out_dir / f"{anchor_id}.abps"
                    env.unwrapped.save_state(tape_path)
                    collected.append(
                        {
                            "anchor_id": anchor_id,
                            "seed": int(seed),
                            "room_id": list(next_snap.room_id),
                            "enemy_count": 0,
                            "enemy_types": [],
                            "is_boss": False,
                            "grid_w": next_snap.grid_w,
                            "grid_h": next_snap.grid_h,
                            "tier": "cleared",
                            "tape_path": str(tape_path),
                        }
                    )
                    saved_rooms.add(next_snap.room_id)
                    saved_this_seed += 1
                snap = next_snap

    return collected


def build_cleared_anchor_pool(
    *,
    seeds: Sequence[int],
    out_dir: str | Path,
    split_name: str,
    n_workers: int = 4,
    base_port: int = 28560,
    max_rooms_per_seed: int = 2,
    max_steps_per_seed: int = 260,
    min_open_doors: int = 2,
    include_start_room: bool = True,
) -> AnchorPool:
    """Collect cleared-room ABPS anchors (start rooms + freshly cleared obstacle rooms) for M3."""
    root_dir = Path(out_dir).resolve()
    tapes_dir = root_dir / f"{split_name}_tapes"
    tapes_dir.mkdir(parents=True, exist_ok=True)

    seed_list = [int(s) for s in seeds]
    n_workers = max(1, min(int(n_workers), len(seed_list)))
    shards: list[list[int]] = [seed_list[i::n_workers] for i in range(n_workers)]

    raw_items: list[dict[str, Any]] = []
    if n_workers == 1:
        raw_items.extend(
            _collect_cleared_worker_shard(
                0,
                shards[0],
                str(tapes_dir),
                base_port,
                max_rooms_per_seed,
                max_steps_per_seed,
                min_open_doors,
                include_start_room,
            )
        )
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futs = [
                ex.submit(
                    _collect_cleared_worker_shard,
                    wid,
                    shard,
                    str(tapes_dir),
                    base_port,
                    max_rooms_per_seed,
                    max_steps_per_seed,
                    min_open_doors,
                    include_start_room,
                )
                for wid, shard in enumerate(shards)
            ]
            for fut in as_completed(futs):
                raw_items.extend(fut.result())

    raw_items.sort(key=lambda x: (x["seed"], x["anchor_id"]))
    anchors = [
        RoomAnchor(
            anchor_id=item["anchor_id"],
            seed=item["seed"],
            room_id=tuple(item["room_id"]),
            enemy_count=item["enemy_count"],
            enemy_types=tuple(item["enemy_types"]),
            is_boss=item["is_boss"],
            grid_w=item["grid_w"],
            grid_h=item["grid_h"],
            tier=item["tier"],
            tape_path=Path(item["tape_path"]).resolve(),
        )
        for item in raw_items
    ]
    pool = AnchorPool(anchors)
    pool.save_manifest(root_dir / f"{split_name}_anchors.json")
    return pool
