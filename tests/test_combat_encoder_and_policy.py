"""Unit tests for M2 visible-v3 combat encoder and recurrent factored CombatPolicy."""
import numpy as np
import torch

from isaac_bridge import schema_v3 as V3

from arbiter.protocol import GoalIntent, GoalKind
from combat.obs_encoder import (
    CANVAS_CHANNELS,
    CANVAS_H,
    CANVAS_W,
    ENTITY_NUM_DIM,
    GOAL_DIM,
    MAX_ENTITIES,
    PLAYER_DIM,
    PREV_ACTION_DIM,
    encode_obs,
)
from combat.policy import CombatPolicy, MOVE_CLASSES, PolicyConfig, SHOOT_CLASSES


def _make_v3_frame(enemies=None, dead=0):
    gw, gh = 15, 9
    canvas = np.zeros((CANVAS_H, CANVAS_W, V3.ROOM_WORDS), dtype=np.float32)
    canvas[1 : gh - 1, 1 : gw - 1, 0] = 1.0  # inside=1, coll=0, solid=0, walkable=1
    canvas[0, 7, 0] = float((1 << 8) | (1 << 9))  # open door at (7, 0)
    P = np.zeros((1, V3.PF), dtype=np.float32)
    P[0, V3.col(V3.P_COLS, "x")] = 240.0  # col 6
    P[0, V3.col(V3.P_COLS, "y")] = 180.0  # row 4
    P[0, V3.col(V3.P_COLS, "hearts")] = 6.0
    P[0, V3.col(V3.P_COLS, "max_hearts")] = 6.0
    P[0, V3.col(V3.P_COLS, "grid_w")] = gw
    P[0, V3.col(V3.P_COLS, "grid_h")] = gh
    P[0, V3.col(V3.P_COLS, "controls")] = 1.0
    P[0, V3.col(V3.P_COLS, "dead")] = float(dead)

    E = np.zeros((len(enemies or []), V3.EF), dtype=np.float32)
    for i, (ex, ey, kind, nflags) in enumerate(enemies or []):
        E[i, V3.col(V3.E_COLS, "type")] = 10
        E[i, V3.col(V3.E_COLS, "variant")] = 2
        E[i, V3.col(V3.E_COLS, "x")] = ex
        E[i, V3.col(V3.E_COLS, "y")] = ey
        E[i, V3.col(V3.E_COLS, "kind")] = kind
        E[i, V3.col(V3.E_COLS, "npc_flags")] = nflags
        E[i, V3.col(V3.E_COLS, "champion")] = 3.0
        E[i, V3.col(V3.E_COLS, "height")] = -40.0
        E[i, V3.col(V3.E_COLS, "anim_id")] = 12345
    return {"P": P, "canvas": canvas, "E": E}


def test_encode_obs_shapes_and_public_aim_label():
    frame = _make_v3_frame(enemies=[(400.0, 180.0, V3.ENTITY_KIND["npc"], 1 | 2 | 8)])
    goal = GoalIntent(kind=GoalKind.GOTO_CELL, target=(10, 4))
    enc = encode_obs(frame, prev_move=3, prev_shoot=2, goal=goal)

    assert enc.player.shape == (PLAYER_DIM,)
    assert enc.canvas.shape == (CANVAS_CHANNELS, CANVAS_H, CANVAS_W)
    assert enc.canvas[5, 0, 7] == 1.0 and enc.canvas[6, 0, 7] == 1.0  # door & door_open on full room canvas
    assert enc.canvas[7, 4, 6] == 1.0  # walkable interior
    assert enc.canvas[8, 4, 6] == 1.0  # player_pos marker at (col=6, row=4)
    assert enc.canvas[9, 4, 10] == 1.0  # goal_pos marker at (col=10, row=4)
    assert enc.entities.shape == (MAX_ENTITIES, ENTITY_NUM_DIM)
    assert enc.entity_variant[0] == 2
    assert enc.entity_anim[0] > 0
    assert enc.entities[0, 22] == 1.0  # champion flag
    assert enc.entities[0, 24] < 0.0   # jump height encoded
    assert enc.entity_mask.sum() == 1
    assert enc.prev_action.shape == (PREV_ACTION_DIM,)
    assert enc.prev_action[3] == 1.0 and enc.prev_action[9 + 2] == 1.0
    assert enc.goal.shape == (GOAL_DIM,)
    assert enc.goal[1] == 1.0 and enc.goal[7] == 1.0
    assert enc.aim_label == 2  # enemy directly to the right -> SHOOTRIGHT

    # GOTO_DOOR aliases identically to GOTO_CELL at the policy input
    enc_door = encode_obs(frame, goal=GoalIntent(kind=GoalKind.GOTO_DOOR, target=(10, 4)))
    np.testing.assert_allclose(enc_door.goal, enc.goal)


def test_encode_obs_handles_empty_and_dead_frames():
    empty = encode_obs({"P": np.zeros((0, V3.PF), np.float32), "E": np.zeros((0, V3.EF), np.float32)})
    assert empty.aim_label == 0 and empty.entity_mask.sum() == 0

    dead = encode_obs(_make_v3_frame(dead=1))
    assert dead.aim_label == 0 and np.all(dead.player == 0.0)


def test_policy_step_and_sequence_hidden_reset_equivalence():
    torch.manual_seed(0)
    policy = CombatPolicy(PolicyConfig(hidden_dim=64, entity_dim=32, use_gru=True))
    policy.eval()

    b, t = 2, 5
    obs_seq = {
        "player": torch.randn(b, t, PLAYER_DIM),
        "canvas": torch.randn(b, t, CANVAS_CHANNELS, CANVAS_H, CANVAS_W),
        "entities": torch.randn(b, t, MAX_ENTITIES, ENTITY_NUM_DIM),
        "entity_type": torch.randint(0, 32, (b, t, MAX_ENTITIES)),
        "entity_variant": torch.randint(0, 16, (b, t, MAX_ENTITIES)),
        "entity_kind": torch.randint(0, 10, (b, t, MAX_ENTITIES)),
        "entity_anim": torch.randint(0, 64, (b, t, MAX_ENTITIES)),
        "entity_mask": torch.zeros(b, t, MAX_ENTITIES, dtype=torch.bool),
        "prev_action": torch.zeros(b, t, PREV_ACTION_DIM),
        "goal": torch.zeros(b, t, GOAL_DIM),
    }
    obs_seq["entity_mask"][:, :, :3] = True
    # Note: step 0 of env 0 has 0 entities -> verify null-entity attention produces finite output!
    obs_seq["entity_mask"][0, 0, :] = False

    dones = torch.zeros(b, t)
    dones[0, 2] = 1.0  # episode resets at t=2 for env 0
    h0 = torch.randn(1, b, 64)

    ml_seq, sl_seq, v_seq, aux_seq = policy.forward_sequence(obs_seq, dones, h0)
    assert ml_seq.shape == (b, t, MOVE_CLASSES)
    assert sl_seq.shape == (b, t, SHOOT_CLASSES)
    assert v_seq.shape == (b, t)
    assert aux_seq.shape == (b, t, SHOOT_CLASSES)
    assert torch.isfinite(ml_seq).all() and torch.isfinite(v_seq).all()

    # Step-by-step forward must match sequence forward identically
    h = h0.clone()
    for step in range(t):
        h = h * (1.0 - dones[:, step]).view(1, b, 1)
        obs_t = {k: v[:, step] for k, v in obs_seq.items()}
        ml, sl, v, aux, h = policy.forward_step(obs_t, h)
        torch.testing.assert_close(ml, ml_seq[:, step], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sl, sl_seq[:, step], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v, v_seq[:, step], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(aux, aux_seq[:, step], atol=1e-5, rtol=1e-5)
