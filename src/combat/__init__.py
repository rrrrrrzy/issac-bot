"""M2/M3 combat RL package: full-room visible-v3 encoding, goal-conditioned factored PPO, real room catalog, and eval."""
from .checkpoint import load_policy_checkpoint
from .goals import (
    GoalEpisodeTracker,
    GoalRewardConfig,
    GoalStepResult,
    bfs_distance_map,
    compute_nav_label,
    geodesic_distance_px,
    is_cell_reached,
    sample_reachable_cell,
)
from .obs_encoder import (
    CANVAS_CHANNELS,
    CANVAS_H,
    CANVAS_W,
    ENTITY_ANIM_BUCKETS,
    ENTITY_KIND_BUCKETS,
    ENTITY_NUM_DIM,
    ENTITY_TYPE_BUCKETS,
    ENTITY_VARIANT_BUCKETS,
    GOAL_DIM,
    MAX_ENTITIES,
    PLAYER_DIM,
    PREV_ACTION_DIM,
    EncodedObs,
    encode_batch_obs,
    encode_goal,
    encode_obs,
    encode_prev_action,
    encode_v3_dict,
)
from .policy import CombatPolicy, MOVE_CLASSES, PolicyConfig, SHOOT_CLASSES
from .policy_adapter import RLCombatPolicy

try:
    from .anchors import AnchorPool, RoomAnchor, build_anchor_pool, build_cleared_anchor_pool, classify_tier
    from .ppo import PPOConfig, RolloutBuffer, ppo_update, save_checkpoint, train_ppo
    from .ppo_m3 import M3PPOConfig, M3RolloutBuffer, load_warmstart_weights, ppo_update_m3, train_m3_ppo
    from .room_catalog import GotoRoomSlot, RoomCatalog, RoomSpec, build_real_room_catalog, probe_miniboss_rooms
except ImportError:  # Optional Linux AIsaac training modules when running standalone locally
    pass

__all__ = [
    "AnchorPool",
    "CANVAS_CHANNELS",
    "CANVAS_H",
    "CANVAS_W",
    "CombatPolicy",
    "ENTITY_ANIM_BUCKETS",
    "ENTITY_KIND_BUCKETS",
    "ENTITY_NUM_DIM",
    "ENTITY_TYPE_BUCKETS",
    "ENTITY_VARIANT_BUCKETS",
    "EncodedObs",
    "GOAL_DIM",
    "GoalEpisodeTracker",
    "GoalRewardConfig",
    "GoalStepResult",
    "GotoRoomSlot",
    "M3PPOConfig",
    "M3RolloutBuffer",
    "MAX_ENTITIES",
    "MOVE_CLASSES",
    "PLAYER_DIM",
    "PPOConfig",
    "PREV_ACTION_DIM",
    "PolicyConfig",
    "RLCombatPolicy",
    "RoomAnchor",
    "RoomCatalog",
    "RoomSpec",
    "RolloutBuffer",
    "SHOOT_CLASSES",
    "bfs_distance_map",
    "build_anchor_pool",
    "build_cleared_anchor_pool",
    "build_real_room_catalog",
    "classify_tier",
    "compute_nav_label",
    "encode_batch_obs",
    "encode_goal",
    "encode_obs",
    "encode_prev_action",
    "encode_v3_dict",
    "geodesic_distance_px",
    "is_cell_reached",
    "load_policy_checkpoint",
    "load_warmstart_weights",
    "ppo_update",
    "ppo_update_m3",
    "probe_miniboss_rooms",
    "sample_reachable_cell",
    "save_checkpoint",
    "train_m3_ppo",
    "train_ppo",
]
