"""Real AB+ game-file room catalog (normal 1x1 & large, Boss, Miniboss) and GotoRoomSlot.

Loads real room layouts directly from the AB+ engine via `goto d.<v>`, `goto s.boss.<v>`,
and `goto s.miniboss.<v>`, then parks a lean `fork()` anchor inside IsaacBatch for ~5ms resets.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from isaac_bridge.abplus import EMPTY_LUA, ROOM_LUA, lua_stats
from isaac_bridge.abplus_geometry import walk_grid
from isaac_bridge.batch_gym import _Slot
from isaac_bridge.disk_state import DiskState, Tape
from isaac_bridge.env import BridgeError
from isaac_bridge.runtime import launch

# Fireplaces (type 33) and Movable TNT (type 292) alone do not constitute combat enemies
_NON_COMBAT_ENEMY_TYPES = {33, 292}
_ROCK_GRID_TYPES = {2, 3, 4, 5, 6, 11, 12, 22}


@dataclass(frozen=True)
class RoomSpec:
    """Metadata for one real AB+ room layout loadable via console `goto`."""

    room_id: str
    category: str  # "normal_1x1" | "normal_large" | "boss" | "miniboss"
    command: str   # e.g. "goto d.123", "goto s.boss.2011", "goto s.miniboss.2030"
    variant: int
    name: str
    gw: int
    gh: int
    enemy_count: int
    enemy_types: tuple[int, ...]
    split: str     # "train" | "eval"
    shape: int = 1  # AB+ room shape (1=1x1, 2/3=narrow, 4..8=2x1/1x2/2x2, 9..12=L-shape)
    rock_count: int = 0
    has_fireplace: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["enemy_types"] = list(self.enemy_types)
        return d

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RoomSpec":
        return cls(
            room_id=str(raw["room_id"]),
            category=str(raw["category"]),
            command=str(raw["command"]),
            variant=int(raw["variant"]),
            name=str(raw.get("name", "")),
            gw=int(raw.get("gw", 15)),
            gh=int(raw.get("gh", 9)),
            enemy_count=int(raw.get("enemy_count", 1)),
            enemy_types=tuple(int(x) for x in raw.get("enemy_types", ())),
            split=str(raw.get("split", "train")),
            shape=int(raw.get("shape", 1)),
            rock_count=int(raw.get("rock_count", 0)),
            has_fireplace=bool(raw.get("has_fireplace", False)),
        )


class RoomCatalog:
    """Stratified train/eval catalog of real AB+ normal, large, boss, and miniboss rooms."""

    def __init__(self, rooms: Sequence[RoomSpec]) -> None:
        self.rooms: list[RoomSpec] = list(rooms)
        self.by_category: dict[str, list[RoomSpec]] = defaultdict(list)
        for r in self.rooms:
            self.by_category[r.category].append(r)
        # Fine-grained sub-pools for narrow, L-shape, crowded, scattered-rock, and fireplace rooms
        normal_all = self.by_category.get("normal_1x1", []) + self.by_category.get("normal_large", [])
        self.narrow_rooms: list[RoomSpec] = [r for r in normal_all if r.shape in (2, 3)]
        self.lshape_rooms: list[RoomSpec] = [r for r in normal_all if r.shape in (9, 10, 11, 12)]
        self.crowded_rooms: list[RoomSpec] = [r for r in normal_all if r.enemy_count >= 5]
        scattered = [r for r in normal_all if 1 <= r.rock_count <= 12]
        self.obstacle_rooms: list[RoomSpec] = scattered if scattered else [r for r in normal_all if r.rock_count >= 1]
        self.fire_rooms: list[RoomSpec] = [r for r in normal_all if r.has_fireplace]

    def __len__(self) -> int:
        return len(self.rooms)

    def filter_split(self, split: str) -> "RoomCatalog":
        return RoomCatalog([r for r in self.rooms if r.split == split])

    def filter_categories(self, categories: Sequence[str]) -> "RoomCatalog":
        allowed = set(categories)
        return RoomCatalog([r for r in self.rooms if r.category in allowed])

    def summary(self) -> dict[str, Any]:
        by_split: dict[str, dict[str, int]] = {}
        for r in self.rooms:
            bucket = by_split.setdefault(r.split, {})
            bucket[r.category] = bucket.get(r.category, 0) + 1
        return {
            "total": len(self.rooms),
            "by_split": by_split,
        }

    def sample_weighted(
        self,
        rng: np.random.Generator,
        weights: Mapping[str, float],
    ) -> tuple[RoomSpec, bool]:
        """Sample a (RoomSpec, cleared_flag) pair according to category weights.

        Special weight keys:
          - `"cleared_obstacle"`: samples from `normal_large` + `normal_1x1` with `cleared_flag=True`
          - `"normal_narrow"`: samples from narrow rooms (shape 2/3)
          - `"normal_lshape"`: samples from L-shaped large rooms (shape 9..12)
          - `"normal_crowded"`: samples from crowded multi-enemy rooms (enemy_count >= 5)
          - `"normal_obstacle"`: samples from single/scattered rock obstacle rooms (1..12 rocks)
          - `"normal_fire"`: samples from combat rooms containing lit fireplaces (type=33)
        """
        special_pools = {
            "normal_narrow": self.narrow_rooms,
            "normal_lshape": self.lshape_rooms,
            "normal_crowded": self.crowded_rooms,
            "normal_obstacle": self.obstacle_rooms,
            "normal_fire": self.fire_rooms,
        }
        keys: list[str] = []
        probs: list[float] = []
        for k, w in weights.items():
            if w <= 0:
                continue
            if k == "cleared_obstacle":
                pool_len = len(self.by_category.get("normal_large", ())) + len(self.by_category.get("normal_1x1", ()))
                if pool_len > 0:
                    keys.append(k)
                    probs.append(float(w))
            elif k in special_pools:
                if special_pools[k]:
                    keys.append(k)
                    probs.append(float(w))
            elif self.by_category.get(k):
                keys.append(k)
                probs.append(float(w))
        if not keys:
            return self.rooms[int(rng.integers(0, len(self.rooms)))], False

        p = np.asarray(probs, dtype=np.float64)
        p /= p.sum()
        chosen = keys[int(rng.choice(len(keys), p=p))]

        if chosen == "cleared_obstacle":
            # Prefer large rooms (2x1 / 1x2 / 2x2) 65% of the time for cleared obstacle navigation
            large = self.by_category.get("normal_large", [])
            small = self.by_category.get("normal_1x1", [])
            if large and (not small or float(rng.random()) < 0.65):
                return large[int(rng.integers(0, len(large)))], True
            return small[int(rng.integers(0, len(small)))], True

        if chosen in special_pools:
            bucket = special_pools[chosen]
            return bucket[int(rng.integers(0, len(bucket)))], False

        bucket = self.by_category[chosen]
        return bucket[int(rng.integers(0, len(bucket)))], False

    def save(self, path: str | Path) -> Path:
        p = Path(path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": self.summary(),
            "rooms": [r.to_dict() for r in self.rooms],
        }
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "RoomCatalog":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([RoomSpec.from_dict(item) for item in payload["rooms"]])


def _assign_stratified_splits(
    items: list[dict[str, Any]],
    *,
    key_fn,
    eval_frac: float = 0.20,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Deterministically assign 80/20 train/eval splits stratified by `key_fn`."""
    rng = np.random.default_rng(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        groups[str(key_fn(item))].append(item)

    out: list[dict[str, Any]] = []
    for gkey in sorted(groups):
        grp = list(groups[gkey])
        order = rng.permutation(len(grp))
        n_eval = max(1, int(round(len(grp) * eval_frac))) if len(grp) >= 2 else 0
        eval_set = set(order[:n_eval].tolist())
        for idx, item in enumerate(grp):
            copied = dict(item)
            copied["split"] = "eval" if idx in eval_set else "train"
            out.append(copied)
    return out


def probe_miniboss_rooms(port: int = 28910) -> list[dict[str, Any]]:
    """Probe the live AB+ engine for all real Miniboss rooms (7 Deadly Sins, Super Sins, Krampus)."""
    found: list[dict[str, Any]] = []
    # Standard AB+ miniboss room variant ranges in 00.special rooms.stb
    candidate_ids = (
        list(range(2000, 2070))
        + list(range(2100, 2170))
        + list(range(2300, 2315))
    )
    with closing(launch("mbcat", port)) as inst:
        root = inst.env.bridge
        root.reset_mode = "floor"
        inst.reset(1)
        for idx, v in enumerate(candidate_ids):
            if idx > 0 and idx % 60 == 0:
                root.reset(phases=[["restart 0"]], settle=2)
            root._send({"cmd": "reset", "commands": [f"goto s.miniboss.{v}"], "settle": 5, "wait_room": False})
            o = root._expect_obs()
            if o["room"]["frame"] <= 8 and o["room"].get("variant") == v:
                enemies = [e for e in o["entities"] if e.get("enemy")]
                if not enemies or o["room"].get("clear"):
                    continue
                found.append(
                    {
                        "room_id": f"miniboss_{v}",
                        "category": "miniboss",
                        "command": f"goto s.miniboss.{v}",
                        "variant": int(v),
                        "name": str(o["room"].get("name", f"miniboss_{v}")),
                        "gw": int(o["room"]["gw"]),
                        "gh": int(o["room"]["gh"]),
                        "enemy_count": len(enemies),
                        "enemy_types": sorted({int(e["type"]) for e in enemies}),
                    }
                )
    return found


def build_real_room_catalog(
    *,
    basement_rooms_json: str | Path,
    basement_boss_pool_json: str | Path,
    out_path: str | Path,
    eval_frac: float = 0.20,
    probe_miniboss: bool = True,
    probe_port: int = 28910,
    seed: int = 2026,
) -> RoomCatalog:
    """Build a unified train/eval RoomCatalog covering normal (1x1 + large), Boss, and Miniboss rooms."""
    raw_rooms = json.loads(Path(basement_rooms_json).read_text(encoding="utf-8"))
    raw_b1_boss = json.loads(Path(basement_boss_pool_json).read_text(encoding="utf-8"))
    b1_boss_variants = {int(r["variant"]): str(r.get("name", "")) for r in raw_b1_boss.get("rooms", [])}

    # 1) Normal Basement I combat rooms (both 1x1 and large 2x1 / 1x2 / 2x2 / L-shape)
    normal_items: list[dict[str, Any]] = []
    for item in raw_rooms.get("normal", []):
        if item.get("clear"):
            continue
        raw_enemies = item.get("enemies", [])
        has_fire = any(int(e["type"]) == 33 for e in raw_enemies)
        enemies = [e for e in raw_enemies if int(e["type"]) not in _NON_COMBAT_ENEMY_TYPES]
        if not enemies:
            continue
        rock_cnt = sum(1 for gk in item.get("grid_kinds", []) if gk and int(gk[0]) in _ROCK_GRID_TYPES)
        gw, gh = int(item.get("gw", 15)), int(item.get("gh", 9))
        cat = "normal_1x1" if (gw <= 15 and gh <= 9) else "normal_large"
        v = int(item["variant"])
        normal_items.append(
            {
                "room_id": f"normal_{v}",
                "category": cat,
                "command": f"goto d.{v}",
                "variant": v,
                "name": str(item.get("name", f"normal_{v}")),
                "gw": gw,
                "gh": gh,
                "enemy_count": len(enemies),
                "enemy_types": sorted({int(e["type"]) for e in enemies}),
                "shape": int(item.get("shape", 1)),
                "rock_count": rock_cnt,
                "has_fireplace": has_fire,
            }
        )

    # 2) Basement I Boss rooms (intersect full boss catalog with Basement I boss pool)
    boss_meta = {int(b["variant"]): b for b in raw_rooms.get("boss", [])}
    boss_items: list[dict[str, Any]] = []
    for v, bname in sorted(b1_boss_variants.items()):
        meta = boss_meta.get(v)
        enemies = meta.get("enemies", []) if meta else []
        gw = int(meta.get("gw", 15)) if meta else 15
        gh = int(meta.get("gh", 9)) if meta else 9
        boss_items.append(
            {
                "room_id": f"boss_{v}",
                "category": "boss",
                "command": f"goto s.boss.{v}",
                "variant": v,
                "name": bname or (str(meta.get("name", "")) if meta else f"boss_{v}"),
                "gw": gw,
                "gh": gh,
                "enemy_count": max(1, len(enemies)),
                "enemy_types": sorted({int(e["type"]) for e in enemies}) if enemies else [],
            }
        )

    # 3) Miniboss rooms probed directly from the live AB+ engine
    miniboss_items = probe_miniboss_rooms(port=probe_port) if probe_miniboss else []

    all_assigned: list[dict[str, Any]] = []
    all_assigned.extend(
        _assign_stratified_splits(
            normal_items,
            key_fn=lambda x: f"{x['category']}_{x['gw']}x{x['gh']}",
            eval_frac=eval_frac,
            seed=seed,
        )
    )
    all_assigned.extend(
        _assign_stratified_splits(
            boss_items,
            key_fn=lambda x: x["name"].split(" (")[0].strip(),
            eval_frac=eval_frac,
            seed=seed + 1,
        )
    )
    if miniboss_items:
        all_assigned.extend(
            _assign_stratified_splits(
                miniboss_items,
                key_fn=lambda x: x["name"].split(" (")[0].strip(),
                eval_frac=eval_frac,
                seed=seed + 2,
            )
        )

    specs = [RoomSpec.from_dict(x) for x in all_assigned]
    specs.sort(key=lambda s: (s.category, s.variant))
    catalog = RoomCatalog(specs)
    catalog.save(out_path)
    return catalog


class GotoRoomSlot(_Slot):
    """IsaacBatch worker slot supporting direct `goto d.<v> / s.boss.<v> / s.miniboss.<v>`
    room loading + `park/reuse` live fork() resets alongside standard ABPS `state` loading."""

    def __init__(self, index, port, task, horizon, profile, db):
        super().__init__(index, port, task, horizon, profile, db)
        self._goto_loads = 0
        self._root_initialized = False
        self._last_goto_spec: dict[str, Any] | None = None

    def _load_goto_room(self, spec: Mapping[str, Any]) -> DiskState:
        e = self.env
        inst = e.instance
        root = inst.env.bridge
        root.reset_mode = "floor"
        if not self._root_initialized:
            inst.reset(1)
            self._root_initialized = True

        command = str(spec["command"])
        base_seed = int(spec.get("seed", 1000)) & 0x7FFFFFFF
        cleared = bool(spec.get("cleared", False))
        player_hp = int(spec.get("player_hp", 6))
        boss_hp_fraction = float(np.clip(float(spec.get("boss_hp_fraction", 1.0)), 0.05, 1.0))
        stats_offsets = spec.get("stats")
        stats_lua = lua_stats(stats_offsets) if stats_offsets is not None else ""

        # Periodically restart run so debug level memory stays lean
        self._goto_loads += 1
        if self._goto_loads % 10 == 0:
            root.reset(phases=[["restart 0"]], settle=2)

        obs_raw = None
        for attempt in range(3):
            cur_seed = (base_seed + attempt * 7919) & 0x7FFFFFFF or 1
            if attempt > 0:
                root.reset(phases=[["restart 0"]], settle=2)
            slot_dir = (cur_seed + attempt) % 4
            root.lua(
                f"Game():GetLevel().LeaveDoor = {(slot_dir + 2) % 4}; "
                f"return os.getenv('ABP_RESEED:{cur_seed}')"
            )
            obs_raw, _ = root.reset(phases=[[command]], settle=8)
            if cleared:
                grid = walk_grid(obs_raw)
                if grid is not None:
                    origin, walkable, neighbours = grid
                    seen, best = set(), []
                    for cell in sorted(walkable):
                        if cell in seen:
                            continue
                        part, todo = [], [cell]
                        seen.add(cell)
                        while todo:
                            c = todo.pop()
                            part.append(c)
                            for nb, _ in neighbours[c]:
                                if nb not in seen:
                                    seen.add(nb)
                                    todo.append(nb)
                        if len(part) > len(best):
                            best = part
                    if len(best) >= 6:
                        rng = np.random.default_rng(cur_seed)
                        col, row = sorted(best)[int(rng.integers(len(best)))]
                        x, y = origin[0] + 40.0 * col, origin[1] + 40.0 * row
                        root.lua(EMPTY_LUA.format(x=x, y=y))
                        for _ in range(45):
                            obs_raw, _, _, _, _ = root.step({}, repeat=1)
                            if obs_raw["room"]["clear"] and not root.visible_enemies(obs_raw):
                                break
                        if obs_raw["room"]["clear"]:
                            break
            else:
                root.lua(
                    ROOM_LUA.format(
                        player_hp=min(player_hp, 6),
                        soul=max(0, player_hp - 6),
                        boss_hp_fraction=boss_hp_fraction,
                        stats=stats_lua,
                        rng_seed=cur_seed,
                        bombs=1,
                        lineage_mode=3,
                        invincible="false",
                        miss_cap=0,
                    )
                )
                obs_raw, _, _, _, _ = root.step({}, repeat=2)
                if not obs_raw["room"]["clear"]:
                    break

        clone = root.fork(lean=True, alarm=3600, reseed=base_seed or 1)
        return DiskState(clone, Tape(base_seed or 1, 0, base_seed or 1))

    def reset(self, *, seed=None, options=None):
        request = options or {}
        if "starts" in request:
            request = request["starts"][self.index]
        if "goto" not in request:
            try:
                return super().reset(seed=seed, options=options)
            except BridgeError:
                if not request.get("reuse") or self._last_goto_spec is None:
                    raise
                # Self-heal expired/crashed parked anchor by reloading the room cleanly
                e = self.env
                if self.anchor is not None:
                    try:
                        self.anchor.close()
                    except Exception:
                        pass
                    self.anchor = None
                e.close()
                game = self._load_goto_room(self._last_goto_spec)
                self.anchor = game
                obs, info = e._begin(self.anchor.fork())
                self.start_hurt = float(e.game.obs.damage_taken)
                return obs, info

        e = self.env
        if e.instance is None:
            e.instance = launch(f"vec{self.port}_{self.index}", self.port + self.index)
        request = dict(request)
        park = bool(request.pop("park", False))
        goto_spec = dict(request.pop("goto"))
        self._last_goto_spec = goto_spec

        if self.anchor is not None:
            self.anchor.close()
            self.anchor = None
        e.close()
        game = self._load_goto_room(goto_spec)
        if park:
            self.anchor = game
            obs, info = e._begin(self.anchor.fork())
        else:
            obs, info = e._begin(game)
        self.start_hurt = float(e.game.obs.damage_taken)
        return obs, info
