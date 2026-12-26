"""Standalone checkpoint loader for CombatPolicy (no isaac_bridge/gymnasium dependency)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .policy import CombatPolicy, PolicyConfig


def load_policy_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[CombatPolicy, dict[str, Any]]:
    """Load a trained M2/M3 CombatPolicy checkpoint onto `device` in eval mode."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    p_cfg = PolicyConfig.from_dict(ckpt["policy_config"])
    policy = CombatPolicy(p_cfg).to(device)
    policy.load_state_dict(ckpt["policy_state_dict"])
    policy.eval()
    return policy, ckpt
