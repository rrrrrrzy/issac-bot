"""M1 scripted stubs: BFS grid navigator, scripted L2 macro policy, heuristic L1 combat policy."""
from __future__ import annotations

from collections import deque
import math
from typing import Iterable, Tuple

from .obs import DoorInfo, RoomSnapshot, RoomType, cell_center
from .protocol import CancelIntent, CombatAction, GoalIntent, GoalKind, Intent, MacroAction

# Direction vector (sx, sy) -> AIsaac MOVE code (schema_v3.MOVE)
_DIR_TO_MOVE: dict[Tuple[int, int], int] = {
    (0, 0): 0,
    (0, -1): 1,   # UP
    (1, -1): 2,   # UP + RIGHT
    (1, 0): 3,    # RIGHT
    (1, 1): 4,    # RIGHT + DOWN
    (0, 1): 5,    # DOWN
    (-1, 1): 6,   # DOWN + LEFT
    (-1, 0): 7,   # LEFT
    (-1, -1): 8,  # LEFT + UP
}

_DOOR_DIR_OFFSET: dict[str, Tuple[int, int]] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}

_OPPOSITE_DIR: dict[str, str] = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left",
}

_AVOID_ROOM_TYPES = {int(RoomType.CURSE), int(RoomType.SACRIFICE)}
_PREFERRED_ROOM_TYPES = {
    int(RoomType.DEFAULT): 0,
    int(RoomType.TREASURE): 1,
    int(RoomType.BOSS): 2,
    int(RoomType.SHOP): 3,
}


def vector_to_move(dx: float, dy: float, deadzone: float = 6.0) -> int:
    """Convert a 2D pixel delta (x right, y down) into an 8-way MOVE action code."""
    sx = 1 if dx > deadzone else (-1 if dx < -deadzone else 0)
    sy = 1 if dy > deadzone else (-1 if dy < -deadzone else 0)
    return _DIR_TO_MOVE[(sx, sy)]


def cardinal_shoot(dx: float, dy: float) -> int:
    """Choose the best 4-way SHOOT code pointing along (dx, dy)."""
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return 0
    if abs(dx) >= abs(dy):
        return 2 if dx > 0 else 4  # SHOOTRIGHT / SHOOTLEFT
    return 3 if dy > 0 else 1      # SHOOTDOWN / SHOOTUP


def bfs_path(
    snapshot: RoomSnapshot,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    *,
    allow_goal_wall: bool = False,
) -> list[Tuple[int, int]] | None:
    """4-neighbor shortest path on snapshot.walkable from start=(c,r) to goal=(c,r)."""
    gw, gh = snapshot.grid_w, snapshot.grid_h
    if gw == 0 or gh == 0:
        return None
    sc, sr = start
    gc, gr = goal
    if not (0 <= sc < gw and 0 <= sr < gh and 0 <= gc < gw and 0 <= gr < gh):
        return None
    if start == goal:
        return [start]

    walkable = snapshot.walkable
    queue: deque[Tuple[int, int]] = deque([start])
    parent: dict[Tuple[int, int], Tuple[int, int] | None] = {start: None}

    while queue:
        c, r = queue.popleft()
        for dc, dr in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nc, nr = c + dc, r + dr
            if not (0 <= nc < gw and 0 <= nr < gh):
                continue
            nxt = (nc, nr)
            if nxt in parent:
                continue
            if nxt == goal:
                if allow_goal_wall or bool(walkable[nr, nc]):
                    parent[nxt] = (c, r)
                    path: list[Tuple[int, int]] = []
                    cur: Tuple[int, int] | None = nxt
                    while cur is not None:
                        path.append(cur)
                        cur = parent[cur]
                    path.reverse()
                    return path
                continue
            if bool(walkable[nr, nc]):
                parent[nxt] = (c, r)
                queue.append(nxt)
    return None


class GridNavigator:
    """Deterministic grid waypoint navigator with door push-through handling."""

    def steer_to_cell(
        self,
        snapshot: RoomSnapshot,
        target: Tuple[int, int],
        *,
        is_door: bool = False,
    ) -> int:
        if snapshot.player is None:
            return 0
        p = snapshot.player
        start = (p.col, p.row)
        path = bfs_path(snapshot, start, target, allow_goal_wall=is_door)
        if path is None:
            # Fallback direct vector if start/target is temporarily blocked
            tx, ty = cell_center(*target)
            return vector_to_move(tx - p.x, ty - p.y)

        if len(path) == 1:
            tx, ty = cell_center(*target)
            return vector_to_move(tx - p.x, ty - p.y, deadzone=4.0)

        # If entering an open door from the adjacent interior cell, align to the door's
        # center line first, then push firmly straight into the door threshold.
        if is_door and len(path) == 2:
            door = next((d for d in snapshot.doors if (d.col, d.row) == target), None)
            tx, ty = cell_center(*target)
            if door is not None and door.direction in _DOOR_DIR_OFFSET:
                odx, ody = _DOOR_DIR_OFFSET[door.direction]
                # Align perpendicular axis before pushing into doorway so we don't snag the wall frame
                if odx == 0 and abs(tx - p.x) > 10.0:
                    return vector_to_move(tx - p.x, 0.0, deadzone=4.0)
                if ody == 0 and abs(ty - p.y) > 10.0:
                    return vector_to_move(0.0, ty - p.y, deadzone=4.0)
                return _DIR_TO_MOVE[(odx, ody)]
            return vector_to_move(tx - p.x, ty - p.y, deadzone=4.0)

        # Follow next cell center (look one cell ahead if close to current cell center to keep smooth)
        nxt = path[1]
        wx, wy = cell_center(*nxt)
        if len(path) >= 3 and math.hypot(wx - p.x, wy - p.y) < 12.0:
            wx, wy = cell_center(*path[2])
        return vector_to_move(wx - p.x, wy - p.y, deadzone=5.0)


class ScriptedMacroPolicy:
    """M1 scripted L2 macro stub: chooses an open door in cleared rooms and navigates through it."""

    def __init__(self, *, door_timeout_frames: int = 240) -> None:
        self.door_timeout_frames = int(door_timeout_frames)
        self.nav = GridNavigator()
        self._last_room_id: Tuple[int, ...] | None = None
        self._last_door_dir: str | None = None
        self._failed_doors: dict[Tuple[int, ...], set[Tuple[int, int]]] = {}
        self._intent_counter: int = 0

    def reset(self) -> None:
        self._last_room_id = None
        self._last_door_dir = None
        self._failed_doors.clear()
        self._intent_counter = 0

    def _select_door(self, snapshot: RoomSnapshot) -> DoorInfo | None:
        open_doors = [
            d
            for d in snapshot.open_doors
            if (d.col, d.row) not in self._failed_doors.get(snapshot.room_id, set())
        ]
        if not open_doors:
            # Reset failed list if everything failed, and retry all open doors
            open_doors = list(snapshot.open_doors)
        if not open_doors:
            return None

        back_dir = _OPPOSITE_DIR.get(self._last_door_dir or "")

        def rank(d: DoorInfo) -> Tuple[int, int, int, int, int]:
            avoid = 1 if d.target_type in _AVOID_ROOM_TYPES else 0
            visited_pen = 1 if d.visited else 0
            back_pen = 1 if (back_dir and d.direction == back_dir and len(open_doors) > 1) else 0
            type_pref = _PREFERRED_ROOM_TYPES.get(d.target_type, 5)
            return (avoid, visited_pen, back_pen, type_pref, d.row * 32 + d.col)

        return min(open_doors, key=rank)

    def plan_intents(
        self,
        snapshot: RoomSnapshot,
        active_goal: GoalIntent | None,
        escalate_reason: str | None,
    ) -> list[Intent]:
        """Low-frequency L2 planning hook: returns zero or more intents to submit to Arbiter."""
        if snapshot.dead:
            return []

        if self._last_room_id is not None and snapshot.room_id != self._last_room_id:
            self._last_room_id = snapshot.room_id
        elif self._last_room_id is None and snapshot.room_id:
            self._last_room_id = snapshot.room_id

        if escalate_reason == "goal_timeout":
            if active_goal is not None and active_goal.kind == GoalKind.GOTO_DOOR and active_goal.target:
                self._failed_doors.setdefault(snapshot.room_id, set()).add(active_goal.target)
            door = self._select_door(snapshot)
            if door is not None:
                self._intent_counter += 1
                self._last_door_dir = door.direction
                return [
                    GoalIntent(
                        kind=GoalKind.GOTO_DOOR,
                        target=(door.col, door.row),
                        timeout_frames=self.door_timeout_frames,
                        id=f"macro_door_{self._intent_counter}",
                    )
                ]
            return [CancelIntent(id="escalate")]

        if escalate_reason == "combat_stall":
            # Resume combat by clearing escalation
            return [CancelIntent(id="escalate")]

        if not snapshot.in_combat and active_goal is None:
            door = self._select_door(snapshot)
            if door is not None:
                self._intent_counter += 1
                self._last_door_dir = door.direction
                return [
                    GoalIntent(
                        kind=GoalKind.GOTO_DOOR,
                        target=(door.col, door.row),
                        timeout_frames=self.door_timeout_frames,
                        id=f"macro_door_{self._intent_counter}",
                    )
                ]
        return []

    def act(
        self,
        snapshot: RoomSnapshot,
        active_goal: GoalIntent | None,
        escalate_reason: str | None,
    ) -> MacroAction:
        """Per-step L2 executor during MACRO (or fallback during ESCALATE)."""
        if snapshot.dead or snapshot.player is None:
            return MacroAction()
        if active_goal is not None and active_goal.target is not None:
            is_door = active_goal.kind == GoalKind.GOTO_DOOR
            move = self.nav.steer_to_cell(snapshot, active_goal.target, is_door=is_door)
            return MacroAction(move=move, shoot=0)
        return MacroAction()


class HeuristicCombatPolicy:
    """M1 L1 combat stub: cardinal aiming + safe kiting/dodging using only move x shoot."""

    def __init__(self, *, preferred_dist: float = 135.0, danger_dist: float = 95.0) -> None:
        self.preferred_dist = float(preferred_dist)
        self.danger_dist = float(danger_dist)
        self.nav = GridNavigator()
        self._tick = 0

    def reset(self) -> None:
        self._tick = 0

    def act(self, snapshot: RoomSnapshot, active_goal: GoalIntent | None) -> CombatAction:
        self._tick += 1
        if snapshot.dead or snapshot.player is None:
            return CombatAction(0, 0)
        p = snapshot.player

        # Pick highest-priority target: closest vulnerable enemy, else closest active enemy
        targets = snapshot.vulnerable_enemies or snapshot.active_enemies
        if not targets:
            # Room not yet marked clear (e.g. spawn delay): hold near room center safely
            center = (snapshot.grid_w // 2, snapshot.grid_h // 2)
            move = self.nav.steer_to_cell(snapshot, center, is_door=False)
            return CombatAction(move=move, shoot=0)

        target = min(targets, key=lambda e: (e.x - p.x) ** 2 + (e.y - p.y) ** 2)
        dx = target.x - p.x
        dy = target.y - p.y
        dist = math.hypot(dx, dy)

        # If macro gave an explicit goal other than CLEAR, respect it
        if active_goal is not None and active_goal.kind == GoalKind.HOLD:
            move = self._evade_vector(snapshot)
            return CombatAction(move=move, shoot=0)
        if active_goal is not None and active_goal.kind in (GoalKind.GOTO_CELL, GoalKind.GOTO_DOOR) and active_goal.target:
            move = self.nav.steer_to_cell(snapshot, active_goal.target, is_door=(active_goal.kind == GoalKind.GOTO_DOOR))
            shoot = cardinal_shoot(dx, dy)
            return CombatAction(move=move, shoot=shoot)

        # Compute repulsive forces from close enemies and hostile projectiles
        vx_des, vy_des = 0.0, 0.0
        for proj in snapshot.projectiles:
            pdx, pdy = p.x - proj.x, p.y - proj.y
            pdist = math.hypot(pdx, pdy)
            if 1.0 < pdist < 120.0:
                w = (120.0 - pdist) / 120.0 * 3.0
                # Perpendicular dodge + push away
                vx_des += (pdx / pdist) * w
                vy_des += (pdy / pdist) * w

        for e in targets:
            edx, edy = p.x - e.x, p.y - e.y
            edist = math.hypot(edx, edy)
            if 1.0 < edist < self.danger_dist:
                w = (self.danger_dist - edist) / self.danger_dist * 4.0
                vx_des += (edx / edist) * w
                vy_des += (edy / edist) * w

        # If not under immediate threat, align on minor axis for clean cardinal shots
        if abs(vx_des) < 0.5 and abs(vy_des) < 0.5:
            if abs(dx) >= abs(dy):
                # Align Y to enemy, keep X at preferred_dist
                vy_des += max(-1.5, min(1.5, dy / 25.0))
                if dist > self.preferred_dist + 35.0:
                    vx_des += 1.0 if dx > 0 else -1.0
                elif dist < self.preferred_dist - 25.0:
                    vx_des += -1.0 if dx > 0 else 1.0
            else:
                # Align X to enemy, keep Y at preferred_dist
                vx_des += max(-1.5, min(1.5, dx / 25.0))
                if dist > self.preferred_dist + 35.0:
                    vy_des += 1.0 if dy > 0 else -1.0
                elif dist < self.preferred_dist - 25.0:
                    vy_des += -1.0 if dy > 0 else 1.0

        # Avoid walking straight into walls/obstacles when retreating
        move = self._pick_safe_move(snapshot, vx_des, vy_des)
        # Shoot along the cardinal axis toward target
        shoot = cardinal_shoot(dx, dy)
        return CombatAction(move=move, shoot=shoot)

    def _evade_vector(self, snapshot: RoomSnapshot) -> int:
        assert snapshot.player is not None
        p = snapshot.player
        vx, vy = 0.0, 0.0
        for e in list(snapshot.active_enemies) + list(snapshot.projectiles):
            dx, dy = p.x - e.x, p.y - e.y
            d = math.hypot(dx, dy)
            if 1.0 < d < 140.0:
                vx += (dx / d) * (140.0 - d) / 140.0
                vy += (dy / d) * (140.0 - d) / 140.0
        return self._pick_safe_move(snapshot, vx, vy)

    def _pick_safe_move(self, snapshot: RoomSnapshot, vx: float, vy: float) -> int:
        assert snapshot.player is not None
        p = snapshot.player
        if abs(vx) < 0.15 and abs(vy) < 0.15:
            return 0
        # Score all 8 directions by alignment with (vx, vy) while penalizing blocked neighbor cells
        best_move = 0
        best_score = -1e9
        norm = math.hypot(vx, vy)
        ux, uy = vx / norm, vy / norm
        for (dc, dr), code in _DIR_TO_MOVE.items():
            if code == 0:
                continue
            nc, nr = p.col + dc, p.row + dr
            if not (0 <= nc < snapshot.grid_w and 0 <= nr < snapshot.grid_h):
                continue
            if not bool(snapshot.walkable[nr, nc]):
                continue
            # Also check diagonal corner clearance
            if dc != 0 and dr != 0:
                if not (bool(snapshot.walkable[p.row, nc]) and bool(snapshot.walkable[nr, p.col])):
                    continue
            dlen = math.hypot(dc, dr)
            score = (dc / dlen) * ux + (dr / dlen) * uy
            if score > best_score:
                best_score = score
                best_move = code
        if best_move == 0 or best_score < -0.2:
            # Fallback to steering toward room center if cornered
            center = (snapshot.grid_w // 2, snapshot.grid_h // 2)
            return self.nav.steer_to_cell(snapshot, center, is_door=False)
        return best_move
