"""M3 goal sampling, public-grid BFS potential shaping, and mid-episode goal tracking.

Strictly uses public visible-v3 RoomSnapshot fields (never touches privileged engine state).
M3 trains 3 unified goal modes (GOTO_DOOR is unified with GOTO_CELL):
  - CLEAR: clear all enemies in an uncleared combat/boss/miniboss room
  - GOTO_CELL: navigate to any reachable cell (in combat or cleared obstacle rooms)
  - HOLD: hold position near an anchor cell while dodging/surviving for a duration
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Mapping, Tuple

import numpy as np

from arbiter._schema_v3 import V3

from arbiter.obs import RoomSnapshot, cell_center
from arbiter.protocol import CombatStyle, GoalIntent, GoalKind
from arbiter.stubs import GridNavigator, vector_to_move

# Native IsaacEnv event flags (from isaac_bridge.tok_obs)
EV_CLEARED = 1
EV_EXPLORE = 2
EV_BOSS = 4
EV_EXIT = 8
EV_ITEM = 16

_CELL = float(V3.CELL)  # 40.0 px
_NAV = GridNavigator()
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
# Matches V3.MOVE: 0=STAY, 1=U, 2=UR, 3=R, 4=RD, 5=D, 6=DL, 7=L, 8=LU
_MOVE_UNIT_VECS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),
    (0.0, -1.0),
    (_INV_SQRT2, -_INV_SQRT2),
    (1.0, 0.0),
    (_INV_SQRT2, _INV_SQRT2),
    (0.0, 1.0),
    (-_INV_SQRT2, _INV_SQRT2),
    (-1.0, 0.0),
    (-_INV_SQRT2, -_INV_SQRT2),
)


def move_smoothness_penalty(
    move: int | None,
    prev_move: int | None,
    *,
    reverse_penalty: float = 0.007,
    turn_penalty: float = 0.0025,
) -> float:
    """Penalize rapid directional reversals/jerks while keeping smooth 45-deg circular kiting free."""
    if move is None or prev_move is None:
        return 0.0
    if move <= 0 or prev_move <= 0 or move == prev_move or move >= 9 or prev_move >= 9:
        return 0.0
    ux0, uy0 = _MOVE_UNIT_VECS[prev_move]
    ux1, uy1 = _MOVE_UNIT_VECS[move]
    dot = ux0 * ux1 + uy0 * uy1
    if dot < -0.2:
        return float(reverse_penalty)
    if dot <= 0.1:
        return float(turn_penalty)
    return 0.0


def bfs_distance_map(
    snapshot: RoomSnapshot,
    target: Tuple[int, int],
    *,
    allow_target_wall: bool = False,
) -> np.ndarray:
    """Compute 4-neighbor BFS grid distance from every walkable cell to `target=(col, row)`."""
    gw, gh = snapshot.grid_w, snapshot.grid_h
    dist = np.full((gh, gw), np.inf, dtype=np.float32)
    if gw == 0 or gh == 0:
        return dist
    tc, tr = target
    if not (0 <= tc < gw and 0 <= tr < gh):
        return dist
    walkable = snapshot.walkable
    if not allow_target_wall and not bool(walkable[tr, tc]):
        return dist

    dist[tr, tc] = 0.0
    q: deque[Tuple[int, int]] = deque([(tc, tr)])
    while q:
        c, r = q.popleft()
        nd = dist[r, c] + 1.0
        for dc, dr in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nc, nr = c + dc, r + dr
            if 0 <= nc < gw and 0 <= nr < gh and bool(walkable[nr, nc]) and nd < dist[nr, nc]:
                dist[nr, nc] = nd
                q.append((nc, nr))
    return dist


def bfs_from_player(snapshot: RoomSnapshot) -> np.ndarray:
    """Compute 4-neighbor BFS grid distance from the player's current cell across walkable cells."""
    if snapshot.player is None:
        return np.full((snapshot.grid_h, snapshot.grid_w), np.inf, dtype=np.float32)
    return bfs_distance_map(
        snapshot,
        (snapshot.player.col, snapshot.player.row),
        allow_target_wall=True,
    )


def geodesic_distance_px(
    snapshot: RoomSnapshot,
    dist_map: np.ndarray,
    target: Tuple[int, int],
) -> float:
    """Continuous rock-aware geodesic distance (pixels) from player to `target`."""
    if snapshot.player is None:
        return 0.0
    p = snapshot.player
    tx, ty = cell_center(target[0], target[1])
    if (p.col, p.row) == target:
        return float(math.hypot(p.x - tx, p.y - ty))

    gw, gh = snapshot.grid_w, snapshot.grid_h
    if dist_map.shape != (gh, gw):
        return float(math.hypot(p.x - tx, p.y - ty))

    best = math.inf
    for dc, dr in ((0, 0), (0, -1), (1, 0), (0, 1), (-1, 0)):
        nc, nr = p.col + dc, p.row + dr
        if 0 <= nc < gw and 0 <= nr < gh:
            d_cell = float(dist_map[nr, nc])
            if math.isfinite(d_cell):
                cx, cy = cell_center(nc, nr)
                cand = d_cell * _CELL + math.hypot(p.x - cx, p.y - cy)
                if cand < best:
                    best = cand

    if math.isfinite(best):
        return float(best)
    return float(math.hypot(p.x - tx, p.y - ty))


def compute_nav_label(snapshot: RoomSnapshot, goal: GoalIntent | None) -> int:
    """Public BFS navigation move label (0..8) for GOTO_CELL (or aliased GOTO_DOOR), or -1 if N/A."""
    if snapshot.dead or snapshot.player is None or goal is None or goal.target is None:
        return -1
    if goal.kind in (GoalKind.GOTO_CELL, GoalKind.GOTO_DOOR):
        return int(_NAV.steer_to_cell(snapshot, goal.target, is_door=(goal.kind == GoalKind.GOTO_DOOR)))
    return -1


def compute_nav_label_fast(
    snapshot: RoomSnapshot,
    goal: GoalIntent | None,
    dist_map: np.ndarray | None,
) -> int:
    """O(1) BFS navigation move label using an already-computed `dist_map` (avoids per-step BFS)."""
    if snapshot.dead or snapshot.player is None or goal is None or goal.target is None:
        return -1
    if goal.kind not in (GoalKind.GOTO_CELL, GoalKind.GOTO_DOOR):
        return -1
    p = snapshot.player
    tc, tr = goal.target
    if (p.col, p.row) == (tc, tr):
        tx, ty = cell_center(tc, tr)
        return int(vector_to_move(tx - p.x, ty - p.y, deadzone=4.0))
    gw, gh = snapshot.grid_w, snapshot.grid_h
    if dist_map is not None and dist_map.shape == (gh, gw):
        best_cell: tuple[int, int] | None = None
        best_d = math.inf
        for dc, dr in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nc, nr = p.col + dc, p.row + dr
            if 0 <= nc < gw and 0 <= nr < gh:
                d = float(dist_map[nr, nc])
                if d < best_d:
                    best_d = d
                    best_cell = (nc, nr)
        if best_cell is not None and math.isfinite(best_d):
            wx, wy = cell_center(*best_cell)
            return int(vector_to_move(wx - p.x, wy - p.y, deadzone=5.0))
    return compute_nav_label(snapshot, goal)


def is_cell_reached(
    snapshot: RoomSnapshot,
    target: Tuple[int, int],
    *,
    arrival_px: float = 20.0,
) -> bool:
    """Exact match to Arbiter._goal_reached for GOTO_CELL."""
    if snapshot.player is None:
        return False
    p = snapshot.player
    if (p.col, p.row) == target:
        return True
    tx, ty = cell_center(target[0], target[1])
    return math.hypot(p.x - tx, p.y - ty) <= arrival_px


def sample_reachable_cell(
    snapshot: RoomSnapshot,
    rng: np.random.Generator,
    *,
    min_dist_cells: int = 3,
    exclude_target: Tuple[int, int] | None = None,
    min_exclude_dist: int = 3,
) -> Tuple[int, int] | None:
    """Sample a walkable, BFS-reachable interior cell away from player (and optional `exclude_target`)."""
    if snapshot.dead or snapshot.player is None:
        return None
    dmap = bfs_from_player(snapshot)
    gw, gh = snapshot.grid_w, snapshot.grid_h

    for min_d in (min_dist_cells, 2, 1):
        cands: list[Tuple[int, int]] = []
        fallback: list[Tuple[int, int]] = []
        for r in range(1, gh - 1):
            for c in range(1, gw - 1):
                d = float(dmap[r, c])
                if not math.isfinite(d) or d < min_d or not bool(snapshot.walkable[r, c]):
                    continue
                if exclude_target is not None:
                    ex_d = abs(c - exclude_target[0]) + abs(r - exclude_target[1])
                    if ex_d >= min_exclude_dist:
                        cands.append((c, r))
                    else:
                        fallback.append((c, r))
                else:
                    cands.append((c, r))
        pool = cands if cands else fallback
        if pool:
            idx = int(rng.integers(0, len(pool)))
            return pool[idx]
    return None


@dataclass
class GoalRewardConfig:
    """Hyperparameters for M3 multi-goal sampling (clear / goto_cell / hold) and mid-episode switching."""

    # Goal sampling weights in normal combat rooms
    combat_p_clear: float = 0.55
    combat_p_goto_cell: float = 0.30
    combat_p_hold: float = 0.15

    # Goal sampling weights in Boss / Miniboss rooms (prioritize full kills while keeping maneuvering)
    boss_p_clear: float = 0.75
    boss_p_goto_cell: float = 0.15
    boss_p_hold: float = 0.10
    boss_clear_mid_switch_prob: float = 0.12

    # Goal sampling weights in cleared obstacle rooms (full-room long-range nav)
    cleared_p_goto_cell: float = 0.85
    cleared_p_hold: float = 0.15

    # Mid-episode chaining & goal-switch rates
    p_continue_after_nonterminal: float = 0.70
    p_mid_segment_switch: float = 0.35
    mid_switch_min_step: int = 12
    mid_switch_max_step: int = 38
    max_segments_per_episode: int = 3

    # Segment horizons (in decision steps; 1 step = 4 logic frames)
    goto_cell_horizon: int = 85
    hold_min_steps: int = 24
    hold_max_steps: int = 40
    clear_horizon: int = 240
    large_clear_horizon: int = 300
    boss_clear_horizon: int = 720

    # Arrival & hold tolerances (pixels)
    cell_arrival_px: float = 20.0
    hold_zone_px: float = 72.0
    hold_min_zone_frac: float = 0.70

    # Potential shaping & terminal bonuses (calibrated to IsaacEnv native rewards)
    shaping_cell_per_cell: float = 0.12
    shaping_step_clip: float = 0.25
    nav_step_penalty: float = 0.008
    nav_speedrun_step_penalty: float = 0.012
    goto_cell_bonus: float = 1.20
    hold_step_bonus: float = 0.02
    hold_drift_penalty: float = 0.03
    hold_complete_bonus: float = 0.80
    goal_timeout_penalty: float = 0.50
    clear_timeout_penalty: float = 0.80
    boss_clear_bonus: float = 1.50
    boss_damage_shaping_scale: float = 2.50
    boss_stall_grace_steps: int = 30
    boss_stall_step_penalty: float = 0.008
    large_clear_bonus: float = 0.50
    escape_penalty: float = 0.60

    # Global low-damage / multi-room survival shaping (kept light in speedrun, amplified in steady)
    base_extra_hurt_penalty: float = 0.05

    # Optional micro-penalties (disabled by default = 0.0 so the larger v2 architecture learns
    # routing, tear angling, smoothness, and circular kiting organically from clean macro rewards)
    move_reverse_penalty: float = 0.0
    move_turn_penalty: float = 0.0
    rock_shot_penalty: float = 0.0
    wasted_shot_penalty: float = 0.0
    speedrun_damage_bonus_scale: float = 2.00
    steady_damage_bonus_scale: float = 1.20
    speedrun_out_of_range_penalty: float = 0.0
    steady_out_of_range_penalty: float = 0.0
    corner_trap_penalty: float = 0.0

    # Style-conditioned CLEAR reward shaping (steady vs speedrun)
    p_speedrun: float = 0.50
    # Speedrun: decisive tempo + strong fast-clear & damage rewards, without timid idling
    speedrun_clear_step_penalty: float = 0.022
    speedrun_boss_step_penalty: float = 0.008
    speedrun_fast_clear_bonus: float = 1.40
    speedrun_no_hit_clear_bonus: float = 0.25
    speedrun_fast_ref_steps: int = 110
    speedrun_boss_fast_ref_steps: int = 560
    # Steady: moderate step penalty + strong hurt penalty + high zero/low-damage clear bonus
    steady_clear_step_penalty: float = 0.005
    steady_extra_hurt_penalty: float = 0.55
    steady_no_hit_clear_bonus: float = 1.10
    steady_low_hit_clear_bonus: float = 0.40


@dataclass
class GoalStepResult:
    """Result of advancing one worker's goal tracker by one environment step."""

    reward: float
    episode_done: bool
    goal_outcome: str | None  # "success" | "timeout" | "fail_left_room" | "fail_death" | None
    completed_kind: str | None  # "clear" | "goto_cell" | "hold" | None
    completed_style: CombatStyle | None
    completed_steps: int
    completed_hurt: float
    switched: bool
    active_goal: GoalIntent | None
    active_style: CombatStyle
    nav_label: int
    hurt_delta: float


class GoalEpisodeTracker:
    """Per-worker M3 goal & style state machine supporting multi-goal episodes and mid-flight switches."""

    def __init__(self, cfg: GoalRewardConfig | None = None) -> None:
        self.cfg = cfg or GoalRewardConfig()
        self.active_goal: GoalIntent | None = None
        self.active_style: CombatStyle = CombatStyle.STEADY
        self.logical_kind: GoalKind = GoalKind.CLEAR
        self.mode_tag: str = "clear"  # clear | goto_cell | hold
        self.room_category: str = "normal_1x1"
        self.target_cell: Tuple[int, int] | None = None
        self.dist_map: np.ndarray | None = None
        self.prev_geo_px: float = 0.0
        self.hold_anchor_xy: Tuple[float, float] | None = None
        self.hold_steps_target: int = 30
        self.hold_in_zone_steps: int = 0
        self.segment_steps: int = 0
        self.segment_hurt: float = 0.0
        self.episode_steps: int = 0
        self.segments_started: int = 0
        self.planned_switch_step: int | None = None
        self.prev_hp: float = 0.0
        self.ep_hurt: float = 0.0
        self.boss_hp_init: float = 0.0
        self.boss_hp_min: float = 0.0
        self.steps_since_boss_dmg: int = 0
        self._goal_id_counter: int = 0

    @staticmethod
    def _player_hp(snapshot: RoomSnapshot) -> float:
        if snapshot.dead or snapshot.player is None:
            return 0.0
        return float(snapshot.player.hearts + snapshot.player.soul)

    def _choose_kind(
        self,
        snapshot: RoomSnapshot,
        rng: np.random.Generator,
        *,
        avoid_kind: GoalKind | None = None,
    ) -> GoalKind:
        c = self.cfg
        if snapshot.in_combat:
            kinds = [GoalKind.CLEAR, GoalKind.GOTO_CELL, GoalKind.HOLD]
            if self.room_category in ("boss", "miniboss"):
                weights = np.array([c.boss_p_clear, c.boss_p_goto_cell, c.boss_p_hold], dtype=np.float64)
            else:
                weights = np.array([c.combat_p_clear, c.combat_p_goto_cell, c.combat_p_hold], dtype=np.float64)
        else:
            kinds = [GoalKind.GOTO_CELL, GoalKind.HOLD]
            weights = np.array([c.cleared_p_goto_cell, c.cleared_p_hold], dtype=np.float64)

        if avoid_kind is not None and len(kinds) > 1:
            for i, k in enumerate(kinds):
                if k == avoid_kind:
                    weights[i] *= 0.20
        total = float(weights.sum())
        probs = weights / total if total > 0 else np.full(len(kinds), 1.0 / len(kinds))
        return kinds[int(rng.choice(len(kinds), p=probs))]

    def _activate_goal(
        self,
        snapshot: RoomSnapshot,
        rng: np.random.Generator,
        *,
        forced_kind: GoalKind | None = None,
        forced_style: CombatStyle | None = None,
        exclude_target: Tuple[int, int] | None = None,
        allow_mid_switch: bool = True,
    ) -> None:
        self._goal_id_counter += 1
        self.segments_started += 1
        self.segment_steps = 0
        self.segment_hurt = 0.0
        self.hold_in_zone_steps = 0
        self.planned_switch_step = None
        init_bhp = snapshot.boss_hp_sum
        self.boss_hp_init = init_bhp if init_bhp > 0.0 else 0.0
        self.boss_hp_min = self.boss_hp_init
        self.steps_since_boss_dmg = 0

        style = (
            forced_style
            if forced_style is not None
            else (CombatStyle.SPEEDRUN if float(rng.random()) < self.cfg.p_speedrun else CombatStyle.STEADY)
        )
        self.active_style = style

        kind = forced_kind if forced_kind is not None else self._choose_kind(snapshot, rng)
        if kind == GoalKind.GOTO_DOOR:
            kind = GoalKind.GOTO_CELL
        if kind == GoalKind.CLEAR and not snapshot.in_combat:
            kind = GoalKind.GOTO_CELL

        if kind == GoalKind.GOTO_CELL:
            cell = sample_reachable_cell(snapshot, rng, exclude_target=exclude_target)
            if cell is not None:
                self.logical_kind = GoalKind.GOTO_CELL
                self.mode_tag = "goto_cell"
                self.target_cell = cell
                self.active_goal = GoalIntent(
                    kind=GoalKind.GOTO_CELL,
                    target=cell,
                    timeout_frames=self.cfg.goto_cell_horizon * 4,
                    id=f"m3_g{self._goal_id_counter}",
                    style=style,
                )
                self.dist_map = bfs_distance_map(snapshot, cell, allow_target_wall=False)
                self.prev_geo_px = geodesic_distance_px(snapshot, self.dist_map, cell)
                self.hold_anchor_xy = None
                self._maybe_schedule_mid_switch(rng, allow_mid_switch)
                return
            kind = GoalKind.HOLD if not snapshot.in_combat else GoalKind.CLEAR

        if kind == GoalKind.HOLD:
            self.logical_kind = GoalKind.HOLD
            self.mode_tag = "hold"
            self.hold_steps_target = int(rng.integers(self.cfg.hold_min_steps, self.cfg.hold_max_steps + 1))
            if snapshot.player is not None:
                p = snapshot.player
                if float(rng.random()) < 0.75:
                    self.target_cell = (p.col, p.row)
                    self.hold_anchor_xy = cell_center(p.col, p.row)
                else:
                    self.target_cell = None
                    self.hold_anchor_xy = (p.x, p.y)
            else:
                self.target_cell = None
                self.hold_anchor_xy = (0.0, 0.0)
            self.dist_map = None
            self.prev_geo_px = 0.0
            self.active_goal = GoalIntent(
                kind=GoalKind.HOLD,
                target=self.target_cell,
                timeout_frames=self.hold_steps_target * 4,
                id=f"m3_g{self._goal_id_counter}",
                style=style,
            )
            self._maybe_schedule_mid_switch(rng, allow_mid_switch)
            return

        # Default: GoalKind.CLEAR
        self.logical_kind = GoalKind.CLEAR
        self.mode_tag = "clear"
        self.target_cell = None
        self.dist_map = None
        self.prev_geo_px = 0.0
        self.hold_anchor_xy = None
        if float(rng.random()) < 0.5:
            self.active_goal = None
        else:
            self.active_goal = GoalIntent(
                kind=GoalKind.CLEAR,
                target=None,
                timeout_frames=None,
                id=f"m3_g{self._goal_id_counter}",
                style=style,
            )
        self._maybe_schedule_mid_switch(rng, allow_mid_switch)

    def _maybe_schedule_mid_switch(self, rng: np.random.Generator, allow: bool) -> None:
        if not allow or self.segments_started >= self.cfg.max_segments_per_episode:
            self.planned_switch_step = None
            return
        sw_prob = self.cfg.p_mid_segment_switch
        if self.logical_kind == GoalKind.CLEAR and self.room_category in ("boss", "miniboss"):
            sw_prob = min(sw_prob, self.cfg.boss_clear_mid_switch_prob)
        if float(rng.random()) < sw_prob:
            lo = self.cfg.mid_switch_min_step
            hi = self.cfg.mid_switch_max_step
            if self.logical_kind == GoalKind.HOLD:
                hi = max(lo + 1, min(hi, self.hold_steps_target - 4))
            self.planned_switch_step = int(rng.integers(lo, max(lo + 1, hi + 1)))
        else:
            self.planned_switch_step = None

    def reset(
        self,
        snapshot: RoomSnapshot,
        rng: np.random.Generator,
        *,
        forced_kind: GoalKind | None = None,
        forced_style: CombatStyle | None = None,
        room_category: str = "normal_1x1",
    ) -> Tuple[GoalIntent | None, CombatStyle, int]:
        self.episode_steps = 0
        self.segments_started = 0
        self.ep_hurt = 0.0
        self.room_category = room_category
        self.prev_hp = self._player_hp(snapshot)
        self._activate_goal(
            snapshot, rng, forced_kind=forced_kind, forced_style=forced_style, allow_mid_switch=True
        )
        return self.active_goal, self.active_style, compute_nav_label_fast(snapshot, self.active_goal, self.dist_map)

    def _switch_mid_episode(self, snapshot: RoomSnapshot, rng: np.random.Generator) -> None:
        prev_target = self.target_cell
        prev_kind = self.logical_kind
        if snapshot.in_combat:
            if prev_kind == GoalKind.CLEAR:
                next_kind = self._choose_kind(snapshot, rng, avoid_kind=GoalKind.CLEAR)
                if next_kind == GoalKind.CLEAR:
                    next_kind = GoalKind.GOTO_CELL
            else:
                next_kind = self._choose_kind(snapshot, rng)
        else:
            next_kind = self._choose_kind(snapshot, rng)
        self._activate_goal(
            snapshot,
            rng,
            forced_kind=next_kind,
            exclude_target=prev_target,
            allow_mid_switch=True,
        )

    def step(
        self,
        prev_snap: RoomSnapshot,
        next_snap: RoomSnapshot,
        native_reward: float,
        env_term: bool,
        env_trunc: bool,
        info: Mapping[str, object],
        rng: np.random.Generator,
        *,
        episode_horizon: int = 340,
        move_action: int | None = None,
        shoot_action: int | None = None,
        prev_move_action: int | None = None,
        ortho_lane_hit: np.ndarray | tuple[float, ...] | list[float] | None = None,
        ortho_clear_norm: np.ndarray | tuple[float, ...] | list[float] | None = None,
        wall_dists_norm: tuple[float, float, float, float] | None = None,
        player_range: float | None = None,
    ) -> GoalStepResult:
        """Compute M3 shaped reward, check goal completion/timeout, and handle mid-episode switches."""
        c = self.cfg
        self.segment_steps += 1
        self.episode_steps += 1

        cur_hp = self._player_hp(next_snap)
        hurt_delta = max(0.0, self.prev_hp - cur_hp) if not next_snap.dead else max(0.0, self.prev_hp)
        self.prev_hp = cur_hp
        self.ep_hurt += hurt_delta
        self.segment_hurt += hurt_delta

        events = int(info.get("events", 0))
        cleared_ev = bool(events & EV_CLEARED)
        explore_ev = bool(events & EV_EXPLORE)
        death = bool(info.get("death", False)) or next_snap.dead
        room_changed = (
            bool(prev_snap.room_id)
            and bool(next_snap.room_id)
            and next_snap.room_id != prev_snap.room_id
        )

        # Recover normalized enemy damage progress [0, 1] directly from IsaacEnv native_reward
        base_events_r = (
            (1.0 if cleared_ev else 0.0)
            + (0.5 if explore_ev else 0.0)
            + (2.0 if bool(events & EV_BOSS) else 0.0)
            + (3.0 if bool(events & EV_EXIT) else 0.0)
            + (0.5 if bool(events & EV_ITEM) else 0.0)
        )
        inferred_damage = (
            float(np.clip(float(native_reward) + 0.75 * hurt_delta + 0.002 - base_events_r, 0.0, 1.0))
            if (not death and not env_term and not env_trunc)
            else 0.0
        )

        reward = float(native_reward)
        if explore_ev:
            reward -= 0.5

        kind = self.logical_kind
        tag = self.mode_tag
        style = self.active_style
        seg_steps = self.segment_steps
        seg_hurt = self.segment_hurt

        # Both styles penalize damage; Steady amplifies damage avoidance much more strongly than Speedrun
        if hurt_delta > 0.0:
            reward -= c.base_extra_hurt_penalty * hurt_delta
            if style == CombatStyle.STEADY:
                reward -= c.steady_extra_hurt_penalty * hurt_delta

        # Smoothness penalty against rapid directional jitter (smooth 45-deg circular kiting is unpenalized)
        if not death and not env_term:
            reward -= move_smoothness_penalty(
                move_action,
                prev_move_action,
                reverse_penalty=c.move_reverse_penalty,
                turn_penalty=c.move_turn_penalty,
            )

            # Penalize shooting straight into rocks/walls or spraying off-lane with no enemy in cardinal lane
            if (
                shoot_action is not None
                and 1 <= shoot_action <= 4
                and ortho_lane_hit is not None
                and len(ortho_lane_hit) >= 4
            ):
                d_idx = shoot_action - 1
                if float(ortho_lane_hit[d_idx]) < 0.5:
                    if ortho_clear_norm is not None and len(ortho_clear_norm) >= 4 and float(ortho_clear_norm[d_idx]) < 0.20:
                        reward -= c.rock_shot_penalty
                    else:
                        reward -= c.wasted_shot_penalty

        if death or env_term:
            return GoalStepResult(
                reward=reward,
                episode_done=True,
                goal_outcome="fail_death" if death else "timeout",
                completed_kind=tag,
                completed_style=style,
                completed_steps=seg_steps,
                completed_hurt=seg_hurt,
                switched=False,
                active_goal=self.active_goal,
                active_style=self.active_style,
                nav_label=-1,
                hurt_delta=hurt_delta,
            )

        # ------------------------------------------------------------------
        # 1) GoalKind.CLEAR (style-conditioned: speedrun vs steady)
        # ------------------------------------------------------------------
        if kind == GoalKind.CLEAR:
            is_boss_cat = self.room_category in ("boss", "miniboss")
            if style == CombatStyle.SPEEDRUN:
                reward -= c.speedrun_boss_step_penalty if is_boss_cat else c.speedrun_clear_step_penalty
            else:
                reward -= c.steady_clear_step_penalty

            # Dense damage-dealt bonus for non-boss rooms (Boss uses monotonic boss_hp shaping below)
            if (not is_boss_cat) and inferred_damage > 0.005:
                dmg_scale = c.speedrun_damage_bonus_scale if style == CombatStyle.SPEEDRUN else c.steady_damage_bonus_scale
                reward += dmg_scale * inferred_damage

            # Engagement & anti-corner-trap shaping during active combat
            if next_snap.player is not None and next_snap.active_enemies:
                p_next = next_snap.player
                min_ed = min(math.hypot(e.x - p_next.x, e.y - p_next.y) for e in next_snap.active_enemies)
                eff_r = player_range if (player_range is not None and player_range > 10.0) else 260.0
                if min_ed > eff_r + 20.0 and inferred_damage <= 0.005:
                    reward -= (
                        c.speedrun_out_of_range_penalty
                        if style == CombatStyle.SPEEDRUN
                        else c.steady_out_of_range_penalty
                    )
                # Discourage backing into a corner when surrounded by 3+ enemies (encourages circular kiting)
                if len(next_snap.active_enemies) >= 3 and wall_dists_norm is not None and min_ed < 180.0:
                    min_h_px = min(float(wall_dists_norm[0]), float(wall_dists_norm[1])) * 520.0
                    min_v_px = min(float(wall_dists_norm[2]), float(wall_dists_norm[3])) * 520.0
                    if min_h_px < 56.0 and min_v_px < 56.0:
                        reward -= c.corner_trap_penalty

            # Monotonic public boss_hp progress shaping (burrow/heal-safe) + anti-stall nudge
            if is_boss_cat and c.boss_damage_shaping_scale > 0.0:
                cur_bhp = next_snap.boss_hp_sum
                if self.boss_hp_init <= 0.0 and cur_bhp > 0.0:
                    self.boss_hp_init = cur_bhp
                    self.boss_hp_min = cur_bhp
                if cur_bhp > 0.0 and self.boss_hp_init > 0.0 and cur_bhp < self.boss_hp_min - 1e-5:
                    delta_frac = (self.boss_hp_min - cur_bhp) / self.boss_hp_init
                    self.boss_hp_min = cur_bhp
                    reward += c.boss_damage_shaping_scale * delta_frac
                    self.steps_since_boss_dmg = 0
                elif not (next_snap.room_clear and len(next_snap.active_enemies) == 0):
                    self.steps_since_boss_dmg += 1
                    if self.steps_since_boss_dmg > c.boss_stall_grace_steps:
                        reward -= c.boss_stall_step_penalty

            if room_changed:
                reward -= c.escape_penalty
                return GoalStepResult(
                    reward=reward,
                    episode_done=True,
                    goal_outcome="fail_left_room",
                    completed_kind=tag,
                    completed_style=style,
                    completed_steps=seg_steps,
                    completed_hurt=seg_hurt,
                    switched=False,
                    active_goal=self.active_goal,
                    active_style=self.active_style,
                    nav_label=-1,
                    hurt_delta=hurt_delta,
                )

            if next_snap.room_clear and len(next_snap.active_enemies) == 0:
                if is_boss_cat:
                    if self.boss_hp_init > 0.0 and self.boss_hp_min > 0.0 and c.boss_damage_shaping_scale > 0.0:
                        reward += c.boss_damage_shaping_scale * (self.boss_hp_min / self.boss_hp_init)
                        self.boss_hp_min = 0.0
                    reward += c.boss_clear_bonus
                elif self.room_category == "normal_large":
                    reward += c.large_clear_bonus
                if style == CombatStyle.SPEEDRUN:
                    ref = c.speedrun_boss_fast_ref_steps if is_boss_cat else c.speedrun_fast_ref_steps
                    speed_frac = max(0.0, 1.0 - float(seg_steps) / float(max(1, ref)))
                    reward += c.speedrun_fast_clear_bonus * speed_frac
                    if seg_hurt <= 1e-4:
                        reward += c.speedrun_no_hit_clear_bonus
                else:
                    if seg_hurt <= 1e-4:
                        reward += c.steady_no_hit_clear_bonus
                    elif seg_hurt <= 1.0 + 1e-4:
                        reward += c.steady_low_hit_clear_bonus
                return GoalStepResult(
                    reward=reward,
                    episode_done=True,
                    goal_outcome="success",
                    completed_kind=tag,
                    completed_style=style,
                    completed_steps=seg_steps,
                    completed_hurt=seg_hurt,
                    switched=False,
                    active_goal=self.active_goal,
                    active_style=self.active_style,
                    nav_label=-1,
                    hurt_delta=hurt_delta,
                )

            if is_boss_cat:
                clear_lim = c.boss_clear_horizon
            elif self.room_category == "normal_large":
                clear_lim = c.large_clear_horizon
            else:
                clear_lim = c.clear_horizon
            if self.segment_steps >= clear_lim or self.episode_steps >= episode_horizon or env_trunc:
                reward -= c.clear_timeout_penalty
                return GoalStepResult(
                    reward=reward,
                    episode_done=True,
                    goal_outcome="timeout",
                    completed_kind=tag,
                    completed_style=style,
                    completed_steps=seg_steps,
                    completed_hurt=seg_hurt,
                    switched=False,
                    active_goal=self.active_goal,
                    active_style=self.active_style,
                    nav_label=-1,
                    hurt_delta=hurt_delta,
                )

            if self.planned_switch_step is not None and self.segment_steps >= self.planned_switch_step:
                self._switch_mid_episode(next_snap, rng)
                return GoalStepResult(
                    reward=reward,
                    episode_done=False,
                    goal_outcome=None,
                    completed_kind=None,
                    completed_style=None,
                    completed_steps=0,
                    completed_hurt=0.0,
                    switched=True,
                    active_goal=self.active_goal,
                    active_style=self.active_style,
                    nav_label=compute_nav_label_fast(next_snap, self.active_goal, self.dist_map),
                    hurt_delta=hurt_delta,
                )

            return GoalStepResult(
                reward=reward,
                episode_done=False,
                goal_outcome=None,
                completed_kind=None,
                completed_style=None,
                completed_steps=0,
                completed_hurt=0.0,
                switched=False,
                active_goal=self.active_goal,
                active_style=self.active_style,
                nav_label=-1,
                hurt_delta=hurt_delta,
            )

        # For non-CLEAR goals, dampen native room_clear bonus (+1.0 -> +0.5) so explicit goal stays primary
        if cleared_ev:
            reward -= 0.5

        # ------------------------------------------------------------------
        # 2) GoalKind.GOTO_CELL
        # ------------------------------------------------------------------
        if kind == GoalKind.GOTO_CELL:
            assert self.target_cell is not None and self.dist_map is not None
            if room_changed:
                reward -= c.escape_penalty
                return GoalStepResult(
                    reward=reward,
                    episode_done=True,
                    goal_outcome="fail_left_room",
                    completed_kind=tag,
                    completed_style=style,
                    completed_steps=seg_steps,
                    completed_hurt=seg_hurt,
                    switched=False,
                    active_goal=self.active_goal,
                    active_style=self.active_style,
                    nav_label=-1,
                    hurt_delta=hurt_delta,
                )

            cur_geo = geodesic_distance_px(next_snap, self.dist_map, self.target_cell)
            delta_cells = (self.prev_geo_px - cur_geo) / _CELL
            shaping = float(np.clip(c.shaping_cell_per_cell * delta_cells, -c.shaping_step_clip, c.shaping_step_clip))
            self.prev_geo_px = cur_geo
            step_pen = c.nav_speedrun_step_penalty if style == CombatStyle.SPEEDRUN else c.nav_step_penalty
            reward += shaping - step_pen

            if is_cell_reached(next_snap, self.target_cell, arrival_px=c.cell_arrival_px):
                reward += c.goto_cell_bonus
                return self._finish_nonterminal_segment(
                    next_snap, rng, reward, outcome="success", completed_kind=tag,
                    completed_style=style, completed_steps=seg_steps, completed_hurt=seg_hurt,
                    episode_horizon=episode_horizon, env_trunc=env_trunc, hurt_delta=hurt_delta,
                )

            if self.segment_steps >= c.goto_cell_horizon or self.episode_steps >= episode_horizon or env_trunc:
                reward -= c.goal_timeout_penalty
                return GoalStepResult(
                    reward=reward,
                    episode_done=True,
                    goal_outcome="timeout",
                    completed_kind=tag,
                    completed_style=style,
                    completed_steps=seg_steps,
                    completed_hurt=seg_hurt,
                    switched=False,
                    active_goal=self.active_goal,
                    active_style=self.active_style,
                    nav_label=-1,
                    hurt_delta=hurt_delta,
                )

            if self.planned_switch_step is not None and self.segment_steps >= self.planned_switch_step:
                self._switch_mid_episode(next_snap, rng)
                return GoalStepResult(
                    reward=reward,
                    episode_done=False,
                    goal_outcome=None,
                    completed_kind=None,
                    completed_style=None,
                    completed_steps=0,
                    completed_hurt=0.0,
                    switched=True,
                    active_goal=self.active_goal,
                    active_style=self.active_style,
                    nav_label=compute_nav_label_fast(next_snap, self.active_goal, self.dist_map),
                    hurt_delta=hurt_delta,
                )

            return GoalStepResult(
                reward=reward,
                episode_done=False,
                goal_outcome=None,
                completed_kind=None,
                completed_style=None,
                completed_steps=0,
                completed_hurt=0.0,
                switched=False,
                active_goal=self.active_goal,
                active_style=self.active_style,
                nav_label=compute_nav_label_fast(next_snap, self.active_goal, self.dist_map),
                hurt_delta=hurt_delta,
            )

        # ------------------------------------------------------------------
        # 3) GoalKind.HOLD
        # ------------------------------------------------------------------
        assert self.hold_anchor_xy is not None
        if room_changed:
            reward -= c.escape_penalty
            return GoalStepResult(
                reward=reward,
                episode_done=True,
                goal_outcome="fail_left_room",
                completed_kind=tag,
                completed_style=style,
                completed_steps=seg_steps,
                completed_hurt=seg_hurt,
                switched=False,
                active_goal=self.active_goal,
                active_style=self.active_style,
                nav_label=-1,
                hurt_delta=hurt_delta,
            )

        if next_snap.player is not None:
            ax, ay = self.hold_anchor_xy
            dist_px = math.hypot(next_snap.player.x - ax, next_snap.player.y - ay)
            if dist_px <= c.hold_zone_px:
                self.hold_in_zone_steps += 1
                reward += c.hold_step_bonus
            else:
                reward -= c.hold_drift_penalty * min(4.0, (dist_px - c.hold_zone_px) / _CELL)

        if self.segment_steps >= self.hold_steps_target:
            zone_frac = self.hold_in_zone_steps / max(1, self.segment_steps)
            if zone_frac >= c.hold_min_zone_frac:
                reward += c.hold_complete_bonus
                outcome = "success"
            else:
                reward -= c.goal_timeout_penalty * 0.5
                outcome = "timeout"
            return self._finish_nonterminal_segment(
                next_snap, rng, reward, outcome=outcome, completed_kind=tag,
                completed_style=style, completed_steps=seg_steps, completed_hurt=seg_hurt,
                episode_horizon=episode_horizon, env_trunc=env_trunc, hurt_delta=hurt_delta,
            )

        if self.episode_steps >= episode_horizon or env_trunc:
            return GoalStepResult(
                reward=reward,
                episode_done=True,
                goal_outcome="timeout",
                completed_kind=tag,
                completed_style=style,
                completed_steps=seg_steps,
                completed_hurt=seg_hurt,
                switched=False,
                active_goal=self.active_goal,
                active_style=self.active_style,
                nav_label=-1,
                hurt_delta=hurt_delta,
            )

        if self.planned_switch_step is not None and self.segment_steps >= self.planned_switch_step:
            self._switch_mid_episode(next_snap, rng)
            return GoalStepResult(
                reward=reward,
                episode_done=False,
                goal_outcome=None,
                completed_kind=None,
                completed_style=None,
                completed_steps=0,
                completed_hurt=0.0,
                switched=True,
                active_goal=self.active_goal,
                active_style=self.active_style,
                nav_label=compute_nav_label_fast(next_snap, self.active_goal, self.dist_map),
                hurt_delta=hurt_delta,
            )

        return GoalStepResult(
            reward=reward,
            episode_done=False,
            goal_outcome=None,
            completed_kind=None,
            completed_style=None,
            completed_steps=0,
            completed_hurt=0.0,
            switched=False,
            active_goal=self.active_goal,
            active_style=self.active_style,
            nav_label=-1,
            hurt_delta=hurt_delta,
        )

    def _finish_nonterminal_segment(
        self,
        snapshot: RoomSnapshot,
        rng: np.random.Generator,
        reward: float,
        *,
        outcome: str,
        completed_kind: str,
        completed_style: CombatStyle,
        completed_steps: int,
        completed_hurt: float,
        episode_horizon: int,
        env_trunc: bool,
        hurt_delta: float,
    ) -> GoalStepResult:
        c = self.cfg
        can_continue = (
            not env_trunc
            and self.segments_started < c.max_segments_per_episode
            and (episode_horizon - self.episode_steps) >= 45
            and float(rng.random()) < c.p_continue_after_nonterminal
        )
        if can_continue:
            self._switch_mid_episode(snapshot, rng)
            return GoalStepResult(
                reward=reward,
                episode_done=False,
                goal_outcome=outcome,
                completed_kind=completed_kind,
                completed_style=completed_style,
                completed_steps=completed_steps,
                completed_hurt=completed_hurt,
                switched=True,
                active_goal=self.active_goal,
                active_style=self.active_style,
                nav_label=compute_nav_label_fast(snapshot, self.active_goal, self.dist_map),
                hurt_delta=hurt_delta,
            )
        return GoalStepResult(
            reward=reward,
            episode_done=True,
            goal_outcome=outcome,
            completed_kind=completed_kind,
            completed_style=completed_style,
            completed_steps=completed_steps,
            completed_hurt=completed_hurt,
            switched=False,
            active_goal=self.active_goal,
            active_style=self.active_style,
            nav_label=-1,
            hurt_delta=hurt_delta,
        )
