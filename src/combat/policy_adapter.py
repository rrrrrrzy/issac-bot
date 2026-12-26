"""Adapter bridging a trained M2 CombatPolicy into M1 Arbiter's CombatFn contract."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch

from arbiter.obs import RoomSnapshot
from arbiter.protocol import CombatAction, CombatStyle, GoalIntent

from .checkpoint import load_policy_checkpoint
from .obs_encoder import encode_obs
from .policy import CombatPolicy


class RLCombatPolicy:
    """Drop-in L1 combat controller for M1 Arbiter using a trained CombatPolicy.

    Usage in an M1/M2 loop:
        rl_combat.bind_obs(raw_obs)
        decision = arbiter.step(snap, frame=frame, combat_fn=rl_combat.act, macro_fn=macro.act)
    """

    def __init__(
        self,
        policy: CombatPolicy,
        *,
        device: str | torch.device = "cpu",
        deterministic: bool = True,
        default_style: CombatStyle = CombatStyle.STEADY,
    ) -> None:
        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        self.policy.eval()
        self.deterministic = deterministic
        self.default_style = default_style

        self._hidden = self.policy.init_hidden(1, self.device)
        self._prev_move: int | None = None
        self._prev_shoot: int | None = None
        self._last_room_id: tuple[int, ...] | None = None
        self._bound_obs: Mapping[str, Any] | None = None

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        deterministic: bool = True,
    ) -> "RLCombatPolicy":
        policy, _ = load_policy_checkpoint(ckpt_path, device=device)
        return cls(policy, device=device, deterministic=deterministic)

    def reset(self) -> None:
        self._hidden = self.policy.init_hidden(1, self.device)
        self._prev_move = None
        self._prev_shoot = None
        self._last_room_id = None
        self._bound_obs = None

    def bind_obs(self, obs: Mapping[str, Any]) -> None:
        """Provide the latest raw visible-v3 Gymnasium obs before calling Arbiter.step."""
        self._bound_obs = obs

    def act(self, snapshot: RoomSnapshot, active_goal: GoalIntent | None) -> CombatAction:
        if snapshot.dead or self._bound_obs is None:
            return CombatAction(0, 0)

        # Reset recurrent hidden state on room transitions (each combat room starts fresh)
        if self._last_room_id is not None and snapshot.room_id != self._last_room_id:
            self._hidden = self.policy.init_hidden(1, self.device)
            self._prev_move = None
            self._prev_shoot = None
        self._last_room_id = snapshot.room_id

        eff_style = active_goal.style if active_goal is not None else self.default_style
        enc = encode_obs(
            self._bound_obs,
            prev_move=self._prev_move,
            prev_shoot=self._prev_shoot,
            goal=active_goal,
            style=eff_style,
        )
        obs_t = {
            "player": torch.as_tensor(enc.player, dtype=torch.float32, device=self.device).unsqueeze(0),
            "canvas": torch.as_tensor(enc.canvas, dtype=torch.float32, device=self.device).unsqueeze(0),
            "entities": torch.as_tensor(enc.entities, dtype=torch.float32, device=self.device).unsqueeze(0),
            "entity_type": torch.as_tensor(enc.entity_type, dtype=torch.long, device=self.device).unsqueeze(0),
            "entity_variant": torch.as_tensor(enc.entity_variant, dtype=torch.long, device=self.device).unsqueeze(0),
            "entity_kind": torch.as_tensor(enc.entity_kind, dtype=torch.long, device=self.device).unsqueeze(0),
            "entity_anim": torch.as_tensor(enc.entity_anim, dtype=torch.long, device=self.device).unsqueeze(0),
            "entity_mask": torch.as_tensor(enc.entity_mask, dtype=torch.bool, device=self.device).unsqueeze(0),
            "prev_action": torch.as_tensor(enc.prev_action, dtype=torch.float32, device=self.device).unsqueeze(0),
            "goal": torch.as_tensor(enc.goal, dtype=torch.float32, device=self.device).unsqueeze(0),
        }
        move_t, shoot_t, _, _, next_h = self.policy.act(
            obs_t, self._hidden, deterministic=self.deterministic
        )
        self._hidden = next_h
        move = int(move_t.item())
        shoot = int(shoot_t.item())
        self._prev_move = move
        self._prev_shoot = shoot
        return CombatAction(move=move, shoot=shoot)
