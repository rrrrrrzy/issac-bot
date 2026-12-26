"""Offline unit tests for M3 goal engine (clear/goto_cell/hold), RoomCatalog, sensitivity, and M3 PPO."""
from pathlib import Path

import numpy as np
import torch

from arbiter.obs import DoorInfo, EntityInfo, PlayerState, RoomSnapshot, cell_center
from arbiter.protocol import CombatStyle, GoalIntent, GoalKind
from combat.eval_m3 import evaluate_enemy_type_sensitivity, evaluate_obstacle_and_fire_probes
from combat.goals import (
    GoalEpisodeTracker,
    GoalRewardConfig,
    bfs_distance_map,
    compute_nav_label,
    geodesic_distance_px,
    move_smoothness_penalty,
)
from combat.obs_encoder import (
    CANVAS_CHANNELS,
    CANVAS_H,
    CANVAS_W,
    ENTITY_NUM_DIM,
    GOAL_DIM,
    MAX_ENTITIES,
    PLAYER_DIM,
    PREV_ACTION_DIM,
    encode_goal,
)
from combat.policy import CombatPolicy, PolicyConfig
from combat.ppo import PPOConfig, save_checkpoint
from combat.ppo_m3 import (
    M3PPOConfig,
    M3RolloutBuffer,
    load_warmstart_weights,
    parse_boss_hp_curriculum,
    ppo_update_m3,
    scheduled_boss_hp_fraction,
)
from combat.room_catalog import RoomCatalog, RoomSpec


def _make_snapshot(
    *,
    px_cell: tuple[int, int] = (3, 4),
    room_id: tuple[int, ...] = (85,),
    room_clear: bool = False,
    open_doors: bool = False,
    blocked_cells: list[tuple[int, int]] | None = None,
    hearts: float = 6.0,
) -> RoomSnapshot:
    gw, gh = 15, 9
    walkable = np.zeros((gh, gw), dtype=bool)
    walkable[1 : gh - 1, 1 : gw - 1] = True
    for bc, br in blocked_cells or []:
        walkable[br, bc] = False

    px, py = cell_center(*px_cell)
    player = PlayerState(
        x=px,
        y=py,
        vx=0.0,
        vy=0.0,
        col=px_cell[0],
        row=px_cell[1],
        hearts=hearts,
        max_hearts=6.0,
        soul=0.0,
        coins=0,
        bombs=1,
        keys=0,
        can_fly=False,
        invulnerable=False,
        controls_enabled=True,
        dead=False,
        stage=1,
        room_type=1,
        grid_w=gw,
        grid_h=gh,
    )
    doors = (
        DoorInfo(7, 0, *cell_center(7, 0), open=open_doors, locked=False, target_type=1, visited=False, clear=False, variant=0, state=0, direction="up"),
        DoorInfo(14, 4, *cell_center(14, 4), open=open_doors, locked=False, target_type=1, visited=False, clear=False, variant=0, state=0, direction="right"),
    )
    enemies = (
        ()
        if room_clear
        else (
            EntityInfo(
                entity_type=10,
                variant=0,
                subtype=0,
                x=420.0,
                y=180.0,
                vx=0.0,
                vy=0.0,
                size=13.0,
                collision_damage=1.0,
                kind=0,
                npc_flags=1 | 2 | 8,
                boss_hp=0.0,
            ),
        )
    )
    return RoomSnapshot(
        dead=False,
        player=player,
        room_id=room_id,
        room_clear=room_clear,
        grid_w=gw,
        grid_h=gh,
        walkable=walkable,
        doors=doors,
        enemies=enemies,
        projectiles=(),
        pickups=(),
        minimap=(),
    )


def test_bfs_geodesic_routes_around_rock_wall():
    wall = [(6, r) for r in range(1, 7)]
    snap_start = _make_snapshot(px_cell=(4, 4), blocked_cells=wall, room_clear=True, open_doors=True)
    target = (8, 4)
    dmap = bfs_distance_map(snap_start, target, allow_target_wall=False)
    assert np.isinf(dmap[4, 6])
    assert dmap[4, 4] == 10.0
    d_start = geodesic_distance_px(snap_start, dmap, target)
    assert abs(d_start - 400.0) < 1e-3

    snap_down = _make_snapshot(px_cell=(4, 5), blocked_cells=wall, room_clear=True, open_doors=True)
    d_down = geodesic_distance_px(snap_down, dmap, target)
    assert d_down < d_start - 30.0

    nav = compute_nav_label(snap_start, GoalIntent(kind=GoalKind.GOTO_CELL, target=target))
    assert 0 <= nav < 9
    assert compute_nav_label(snap_start, GoalIntent(kind=GoalKind.CLEAR)) == -1


def test_goal_tracker_goto_cell_shaping_and_arrival():
    rng = np.random.default_rng(11)
    cfg = GoalRewardConfig(p_continue_after_nonterminal=0.0, p_mid_segment_switch=0.0)
    tracker = GoalEpisodeTracker(cfg)

    s0 = _make_snapshot(px_cell=(3, 4), room_clear=False)
    tracker.reset(s0, rng, forced_kind=GoalKind.GOTO_CELL)
    assert tracker.logical_kind == GoalKind.GOTO_CELL

    tracker.target_cell = (5, 4)
    tracker.dist_map = bfs_distance_map(s0, (5, 4))
    tracker.prev_geo_px = geodesic_distance_px(s0, tracker.dist_map, (5, 4))

    s1 = _make_snapshot(px_cell=(4, 4), room_clear=False)
    r1 = tracker.step(s0, s1, native_reward=-0.002, env_term=False, env_trunc=False, info={"events": 0}, rng=rng)
    assert not r1.episode_done and r1.reward > 0.08

    r_back = tracker.step(s1, s0, native_reward=-0.002, env_term=False, env_trunc=False, info={"events": 0}, rng=rng)
    assert r_back.reward < -0.08
    assert r1.reward + r_back.reward < 0.0

    s2 = _make_snapshot(px_cell=(5, 4), room_clear=False)
    r_arr = tracker.step(s0, s2, native_reward=-0.002, env_term=False, env_trunc=False, info={"events": 0}, rng=rng)
    assert r_arr.episode_done and r_arr.goal_outcome == "success" and r_arr.completed_kind == "goto_cell"
    assert r_arr.reward > cfg.goto_cell_bonus


def test_goal_tracker_hold_and_mid_episode_switch_without_goto_door():
    rng = np.random.default_rng(33)
    cfg = GoalRewardConfig(
        hold_min_steps=5,
        hold_max_steps=5,
        p_continue_after_nonterminal=0.0,
        p_mid_segment_switch=0.0,
    )
    tracker = GoalEpisodeTracker(cfg)
    s0 = _make_snapshot(px_cell=(5, 4), room_clear=False)
    tracker.reset(s0, rng, forced_kind=GoalKind.HOLD)
    assert tracker.logical_kind == GoalKind.HOLD
    for _ in range(4):
        r = tracker.step(s0, s0, native_reward=-0.002, env_term=False, env_trunc=False, info={"events": 0}, rng=rng)
        assert not r.episode_done and r.reward > 0.0
    r_last = tracker.step(s0, s0, native_reward=-0.002, env_term=False, env_trunc=False, info={"events": 0}, rng=rng)
    assert r_last.episode_done and r_last.goal_outcome == "success" and r_last.completed_kind == "hold"

    # Mid-episode switch during CLEAR never samples GOTO_DOOR
    cfg_sw = GoalRewardConfig(p_mid_segment_switch=1.0, mid_switch_min_step=2, mid_switch_max_step=2)
    t_sw = GoalEpisodeTracker(cfg_sw)
    t_sw.reset(s0, rng, forced_kind=GoalKind.CLEAR)
    t_sw.step(s0, s0, native_reward=-0.002, env_term=False, env_trunc=False, info={"events": 0}, rng=rng)
    r_b = t_sw.step(s0, s0, native_reward=-0.002, env_term=False, env_trunc=False, info={"events": 0}, rng=rng)
    assert r_b.switched and not r_b.episode_done
    assert t_sw.logical_kind in (GoalKind.GOTO_CELL, GoalKind.HOLD)


def test_room_catalog_roundtrip_and_weighted_sampling(tmp_path: Path):
    specs = [
        RoomSpec("normal_1", "normal_1x1", "goto d.1", 1, "n1", 15, 9, 2, (10,), "train", shape=2, rock_count=4, has_fireplace=True),
        RoomSpec("normal_2", "normal_large", "goto d.2", 2, "n2", 28, 16, 6, (10, 12), "train", shape=9, rock_count=0, has_fireplace=False),
        RoomSpec("boss_2011", "boss", "goto s.boss.2011", 2011, "Duke", 15, 9, 1, (67,), "train", shape=1),
        RoomSpec("miniboss_2000", "miniboss", "goto s.miniboss.2000", 2000, "Wrath", 15, 9, 1, (48,), "eval", shape=1),
    ]
    cat = RoomCatalog(specs)
    p = cat.save(tmp_path / "cat.json")
    loaded = RoomCatalog.load(p)
    assert len(loaded) == 4
    assert len(loaded.filter_split("train")) == 3
    assert len(loaded.filter_split("eval")) == 1

    rng = np.random.default_rng(7)
    train_cat = loaded.filter_split("train")
    spec_boss, clr_boss = train_cat.sample_weighted(rng, {"boss": 1.0})
    assert spec_boss.category == "boss" and clr_boss is False
    spec_clr, clr_flag = train_cat.sample_weighted(rng, {"cleared_obstacle": 1.0})
    assert spec_clr.category in ("normal_1x1", "normal_large") and clr_flag is True
    spec_nar, _ = train_cat.sample_weighted(rng, {"normal_narrow": 1.0})
    assert spec_nar.shape == 2
    spec_l, _ = train_cat.sample_weighted(rng, {"normal_lshape": 1.0})
    assert spec_l.shape == 9
    spec_cr, _ = train_cat.sample_weighted(rng, {"normal_crowded": 1.0})
    assert spec_cr.enemy_count >= 5
    spec_obs, _ = train_cat.sample_weighted(rng, {"normal_obstacle": 1.0})
    assert spec_obs.rock_count >= 1
    spec_fire, _ = train_cat.sample_weighted(rng, {"normal_fire": 1.0})
    assert spec_fire.has_fireplace is True


def test_m3_warmstart_ppo_update_and_enemy_variant_sensitivity(tmp_path: Path):
    torch.manual_seed(99)
    # Test cross-architecture warm-start from v5 (n_queries=4, player_dim=24, entity_num_dim=30) -> v6 (n_queries=8, 32, 31)
    v5_policy = CombatPolicy(
        PolicyConfig(
            hidden_dim=64,
            entity_dim=32,
            n_queries=4,
            use_gru=True,
            use_aux_nav=True,
            use_anim_emb=False,
            use_local_crop=True,
            player_dim=24,
            canvas_channels=13,
            entity_num_dim=30,
        )
    )
    v5_opt = torch.optim.Adam(v5_policy.parameters(), lr=1e-3)
    v5_ckpt = save_checkpoint(
        tmp_path / "m3_v5.pt",
        policy=v5_policy,
        optimizer=v5_opt,
        cfg=PPOConfig(hidden_dim=64, entity_dim=32, device="cpu"),
        global_steps=1000,
        update_idx=10,
        metrics={"clear_rate": 0.8},
    )

    m3_policy = CombatPolicy(PolicyConfig(hidden_dim=64, entity_dim=32, n_queries=8, use_gru=True, use_aux_nav=True))
    assert m3_policy.anim_emb is None and m3_policy.local_cnn is not None
    ws = load_warmstart_weights(m3_policy, v5_ckpt, torch.device("cpu"))
    assert "player_enc.0.weight" in ws["_warmstart_info"]["adapted_keys"]
    assert "queries" in ws["_warmstart_info"]["adapted_keys"]
    assert "entity_enc.0.weight" in ws["_warmstart_info"]["adapted_keys"]
    assert "fusion.0.weight" in ws["_warmstart_info"]["adapted_keys"]
    assert m3_policy.aux_nav_head is not None
    torch.testing.assert_close(m3_policy.move_head.weight, v5_policy.move_head.weight)
    # Verify exact block alignment of prev_action+goal in player_enc.0 and local_feat in fusion.0
    torch.testing.assert_close(m3_policy.player_enc[0].weight[:, 32:54], v5_policy.player_enc[0].weight[:, 24:46])
    torch.testing.assert_close(m3_policy.queries[:4], v5_policy.queries)
    torch.testing.assert_close(m3_policy.fusion[0].weight[:, 128 + 8 * 32 + 128 :], v5_policy.fusion[0].weight[:, 128 + 4 * 32 + 128 :])

    m3_cfg = M3PPOConfig(
        num_envs=2,
        rollout_steps=8,
        chunk_len=4,
        hidden_dim=64,
        entity_dim=32,
        ppo_epochs=2,
        minibatch_chunks=2,
        aux_aim_coef=0.2,
        aux_nav_coef=0.25,
        device="cpu",
    )
    m3_opt = torch.optim.Adam(m3_policy.parameters(), lr=1e-3)
    buf = M3RolloutBuffer(m3_cfg.rollout_steps, m3_cfg.num_envs, m3_cfg.hidden_dim)
    rng = np.random.default_rng(99)
    for step in range(m3_cfg.rollout_steps):
        obs_b = {
            "player": rng.standard_normal((2, PLAYER_DIM)).astype(np.float32),
            "canvas": rng.standard_normal((2, CANVAS_CHANNELS, CANVAS_H, CANVAS_W)).astype(np.float32),
            "entities": rng.standard_normal((2, MAX_ENTITIES, ENTITY_NUM_DIM)).astype(np.float32),
            "entity_type": rng.integers(0, 16, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_variant": rng.integers(0, 8, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_kind": rng.integers(0, 8, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_anim": rng.integers(0, 32, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_mask": np.zeros((2, MAX_ENTITIES), dtype=bool),
            "prev_action": np.zeros((2, PREV_ACTION_DIM), dtype=np.float32),
            "goal": rng.standard_normal((2, GOAL_DIM)).astype(np.float32),
            "aim_label": np.array([2, 0], dtype=np.int64),
        }
        obs_b["entity_mask"][:, :2] = True
        buf.add(
            obs_b,
            nav_labels=np.array([3, -1], dtype=np.int64),
            hidden_before=np.zeros((2, 64), dtype=np.float32),
            episode_start=np.array([1.0 if step == 0 else 0.0, 1.0 if step == 0 else 0.0], dtype=np.float32),
            move=np.array([3, 1], dtype=np.int64),
            shoot=np.array([2, 0], dtype=np.int64),
            logp=np.array([-3.2, -3.2], dtype=np.float32),
            value=np.array([0.1, 0.2], dtype=np.float32),
            reward=np.array([0.3, 0.1], dtype=np.float32),
            step_done=np.array([0.0, 0.0], dtype=np.float32),
        )
    buf.compute_gae(last_values=np.array([0.1, 0.1], dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    stats = ppo_update_m3(m3_policy, m3_opt, buf, m3_cfg, torch.device("cpu"), ent_coef=0.01)
    assert all(np.isfinite(v) for v in stats.values())
    assert stats["aux_nav_loss"] > 0.0 and stats["aux_aim_loss"] > 0.0

    # Counterfactual sensitivity & rock/fire probes must respond strictly (>0)
    sens = evaluate_enemy_type_sensitivity(m3_policy, device="cpu")
    assert sens["pair_total_variation"]["BoomFly_vs_RedBoomFly"]["move_tv"] > 0.0
    assert sens["pair_total_variation"]["Monstro_ground_vs_Monstro_air"]["move_tv"] > 0.0

    probes = evaluate_obstacle_and_fire_probes(m3_policy, device="cpu")
    assert probes["rock_wall_3cell"]["open_los_clear"] == 1.0
    assert probes["rock_wall_3cell"]["rock_los_clear"] == 0.0
    assert probes["rock_wall_3cell"]["open_ortho_hit_right"] == 1.0
    assert probes["rock_wall_3cell"]["rock_ortho_hit_right"] == 0.0
    assert probes["rock_wall_3cell"]["rock_aim_label"] == 0
    assert probes["rock_wall_3cell"]["move_tv"] > 0.0
    assert probes["single_rock_1cell"]["ortho_hit_right"] == 0.0
    assert probes["single_rock_1cell"]["aim_label"] == 0
    assert probes["pit_3cell"]["pit_los_clear"] == 1.0
    assert probes["pit_3cell"]["pit_ortho_hit_right"] == 1.0
    assert probes["adjacent_fire_type33"]["fire_env_hazard_flag"] == 1.0
    assert probes["adjacent_fire_type33"]["fire_is_enemy_flag"] == 0.0
    assert probes["adjacent_fire_type33"]["fire_canvas_hazard"] == 1.0
    assert probes["adjacent_fire_type33"]["fire_canvas_enemy"] == 0.0
    assert probes["adjacent_fire_type33"]["move_tv"] > 0.0
    assert probes["diagonal_off_axis"]["ortho_hit_any"] == 0.0
    assert probes["gaper_range_engagement"]["dist_320_speedrun"]["ortho_hit_right"] == 0.0
    assert "steady_tangential_prob" in probes["crowded_6_enemies_kiting"]


def test_v6_smoothness_wasted_shot_dense_damage_and_out_of_range_shaping():
    # Smooth 45-deg circular kiting is free; 90-deg turn lightly penalized; 180-deg reversal strongly penalized
    assert move_smoothness_penalty(2, 3) == 0.0  # R -> UR (45 deg)
    assert move_smoothness_penalty(3, 3) == 0.0  # R -> R
    assert move_smoothness_penalty(1, 3) > 0.0   # R -> U (90 deg)
    assert move_smoothness_penalty(7, 3) > move_smoothness_penalty(1, 3)  # R -> L (180 deg)

    rng = np.random.default_rng(19)
    # Default config uses clean macro-only rewards (no micromanagement penalties)
    default_cfg = GoalRewardConfig(p_mid_segment_switch=0.0)
    assert default_cfg.move_reverse_penalty == 0.0
    assert default_cfg.rock_shot_penalty == 0.0
    assert default_cfg.wasted_shot_penalty == 0.0
    assert default_cfg.corner_trap_penalty == 0.0

    # Dense enemy damage bonus amplifies native damage reward under default macro-only config
    s_fight = _make_snapshot(px_cell=(5, 4), room_clear=False, hearts=6.0)
    tr_clean = GoalEpisodeTracker(default_cfg)
    tr_clean.reset(s_fight, rng, forced_kind=GoalKind.CLEAR, forced_style=CombatStyle.SPEEDRUN)
    r_dmg = tr_clean.step(
        s_fight, s_fight, 0.25 - 0.002, False, False, {"events": 0}, rng,
        move_action=3, prev_move_action=3, shoot_action=2,
        ortho_lane_hit=[0.0, 1.0, 0.0, 0.0], ortho_clear_norm=[0.5, 0.8, 0.5, 0.5],
    )
    assert r_dmg.reward > 0.25 + 0.25 * default_cfg.speedrun_damage_bonus_scale - 0.05

    # Optional micro-penalties still function cleanly when explicitly enabled
    cfg_micro = GoalRewardConfig(p_mid_segment_switch=0.0, move_reverse_penalty=0.007, rock_shot_penalty=0.008)
    tr = GoalEpisodeTracker(cfg_micro)
    tr.reset(s_fight, rng, forced_kind=GoalKind.CLEAR, forced_style=CombatStyle.SPEEDRUN)
    r_ok = tr.step(
        s_fight, s_fight, -0.002, False, False, {"events": 0}, rng,
        move_action=3, prev_move_action=3, shoot_action=2,
        ortho_lane_hit=[0.0, 1.0, 0.0, 0.0], ortho_clear_norm=[0.5, 0.8, 0.5, 0.5],
    )
    r_bad = tr.step(
        s_fight, s_fight, -0.002, False, False, {"events": 0}, rng,
        move_action=7, prev_move_action=3, shoot_action=2,
        ortho_lane_hit=[0.0, 0.0, 0.0, 0.0], ortho_clear_norm=[0.5, 0.05, 0.5, 0.5],
    )
    assert r_bad.reward < r_ok.reward - (cfg_micro.move_reverse_penalty + cfg_micro.rock_shot_penalty) + 1e-5


def test_v2_lstm_rollout_buffer_ppo_update_and_checkpoint_roundtrip(tmp_path: Path):
    torch.manual_seed(17)
    p_cfg = PolicyConfig(
        hidden_dim=64,
        entity_dim=32,
        n_queries=8,
        n_attn_heads=4,
        n_entity_layers=2,
        use_gru=True,
        rnn_type="lstm",
        arch_version="v2",
        use_aux_nav=True,
    )
    policy = CombatPolicy(p_cfg)
    assert policy.hidden_slots == 2
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    m3_cfg = M3PPOConfig(
        num_envs=2,
        rollout_steps=8,
        chunk_len=4,
        hidden_dim=64,
        entity_dim=32,
        n_queries=8,
        n_attn_heads=4,
        n_entity_layers=2,
        rnn_type="lstm",
        arch_version="v2",
        ppo_epochs=2,
        minibatch_chunks=2,
        aux_aim_coef=0.08,
        aux_nav_coef=0.25,
        device="cpu",
    )
    buf = M3RolloutBuffer(m3_cfg.rollout_steps, m3_cfg.num_envs, m3_cfg.hidden_dim, hidden_slots=policy.hidden_slots)
    rng = np.random.default_rng(17)
    for step in range(m3_cfg.rollout_steps):
        obs_b = {
            "player": rng.standard_normal((2, PLAYER_DIM)).astype(np.float32),
            "canvas": rng.standard_normal((2, CANVAS_CHANNELS, CANVAS_H, CANVAS_W)).astype(np.float32),
            "entities": rng.standard_normal((2, MAX_ENTITIES, ENTITY_NUM_DIM)).astype(np.float32),
            "entity_type": rng.integers(0, 16, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_variant": rng.integers(0, 8, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_kind": rng.integers(0, 8, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_anim": rng.integers(0, 32, size=(2, MAX_ENTITIES), dtype=np.int64),
            "entity_mask": np.zeros((2, MAX_ENTITIES), dtype=bool),
            "prev_action": np.zeros((2, PREV_ACTION_DIM), dtype=np.float32),
            "goal": rng.standard_normal((2, GOAL_DIM)).astype(np.float32),
            "aim_label": np.array([2, 0], dtype=np.int64),
        }
        obs_b["entity_mask"][:, :3] = True
        buf.add(
            obs_b,
            nav_labels=np.array([3, -1], dtype=np.int64),
            hidden_before=np.zeros((2, 2, 64), dtype=np.float32),
            episode_start=np.array([1.0 if step == 0 else 0.0, 1.0 if step == 0 else 0.0], dtype=np.float32),
            move=np.array([3, 1], dtype=np.int64),
            shoot=np.array([2, 0], dtype=np.int64),
            logp=np.array([-3.2, -3.2], dtype=np.float32),
            value=np.array([0.1, 0.2], dtype=np.float32),
            reward=np.array([0.3, 0.1], dtype=np.float32),
            step_done=np.array([0.0, 0.0], dtype=np.float32),
        )
    buf.compute_gae(last_values=np.array([0.1, 0.1], dtype=np.float32), gamma=0.99, gae_lambda=0.95)
    stats = ppo_update_m3(policy, opt, buf, m3_cfg, torch.device("cpu"), ent_coef=0.01)
    assert all(np.isfinite(v) for v in stats.values())
    assert stats["aux_aim_loss"] > 0.0 and stats["aux_nav_loss"] > 0.0

    ckpt = save_checkpoint(
        tmp_path / "v2_lstm.pt",
        policy=policy,
        optimizer=opt,
        cfg=m3_cfg,  # type: ignore[arg-type]
        global_steps=100,
        update_idx=1,
        metrics=stats,
    )
    from combat.checkpoint import load_policy_checkpoint

    loaded, _ = load_policy_checkpoint(ckpt, device="cpu")
    assert loaded.config.arch_version == "v2" and loaded.config.rnn_type == "lstm"
    assert loaded.hidden_slots == 2
    for p1, p2 in zip(policy.parameters(), loaded.parameters()):
        torch.testing.assert_close(p1, p2)


def test_speedrun_vs_steady_clear_rewards_and_goal_encoding():
    g_std = encode_goal(GoalIntent(kind=GoalKind.CLEAR, style=CombatStyle.STEADY), 100.0, 100.0)
    g_spd = encode_goal(GoalIntent(kind=GoalKind.CLEAR, style=CombatStyle.SPEEDRUN), 100.0, 100.0)
    assert g_std[2] == 0.0 and g_spd[2] == 1.0

    rng = np.random.default_rng(5)
    cfg = GoalRewardConfig(p_mid_segment_switch=0.0)
    s_fight = _make_snapshot(px_cell=(5, 4), room_clear=False, hearts=6.0)
    s_hurt = _make_snapshot(px_cell=(5, 4), room_clear=False, hearts=5.0)
    s_clear = _make_snapshot(px_cell=(5, 4), room_clear=True, hearts=6.0)

    # 1) Speedrun has larger per-step time penalty than Steady, and awards fast-clear bonus
    t_spd = GoalEpisodeTracker(cfg)
    t_spd.reset(s_fight, rng, forced_kind=GoalKind.CLEAR, forced_style=CombatStyle.SPEEDRUN)
    t_std = GoalEpisodeTracker(cfg)
    t_std.reset(s_fight, rng, forced_kind=GoalKind.CLEAR, forced_style=CombatStyle.STEADY)

    r_spd_step = t_spd.step(s_fight, s_fight, -0.002, False, False, {"events": 0}, rng)
    r_std_step = t_std.step(s_fight, s_fight, -0.002, False, False, {"events": 0}, rng)
    assert r_spd_step.reward < r_std_step.reward - 0.005

    # 2) Steady penalizes taking damage more heavily than Speedrun
    r_spd_hurt = t_spd.step(s_fight, s_hurt, -0.752, False, False, {"events": 0}, rng)
    r_std_hurt = t_std.step(s_fight, s_hurt, -0.752, False, False, {"events": 0}, rng)
    assert r_std_hurt.reward < r_spd_hurt.reward - 0.25

    # 3) Zero-hit clear awards steady_no_hit_clear_bonus; fast clear awards speedrun_fast_clear_bonus
    t_std_nh = GoalEpisodeTracker(cfg)
    t_std_nh.reset(s_fight, rng, forced_kind=GoalKind.CLEAR, forced_style=CombatStyle.STEADY)
    r_nh = t_std_nh.step(s_fight, s_clear, 1.0, False, False, {"events": 1}, rng)
    assert r_nh.episode_done and r_nh.goal_outcome == "success"
    assert r_nh.reward > 1.0 + cfg.steady_no_hit_clear_bonus - 0.01

    t_spd_fc = GoalEpisodeTracker(cfg)
    t_spd_fc.reset(s_fight, rng, forced_kind=GoalKind.CLEAR, forced_style=CombatStyle.SPEEDRUN)
    r_fc = t_spd_fc.step(s_fight, s_clear, 1.0, False, False, {"events": 1}, rng)
    assert r_fc.episode_done and r_fc.goal_outcome == "success"
    assert r_fc.reward > 1.0 + cfg.speedrun_fast_clear_bonus * 0.90


def test_boss_hp_curriculum_schedule_and_boss_goal_tuning():
    sched = parse_boss_hp_curriculum("0.0:0.25, 0.25:0.55, 0.55:1.0")
    assert sched == ((0.0, 0.25), (0.25, 0.55), (0.55, 1.0))
    assert scheduled_boss_hp_fraction(0.0, sched) == 0.25
    assert scheduled_boss_hp_fraction(0.24, sched) == 0.25
    assert scheduled_boss_hp_fraction(0.25, sched) == 0.55
    assert scheduled_boss_hp_fraction(0.54, sched) == 0.55
    assert scheduled_boss_hp_fraction(0.55, sched) == 1.0
    assert scheduled_boss_hp_fraction(1.0, sched) == 1.0
    assert parse_boss_hp_curriculum("1.0") == ((0.0, 1.0),)

    # Boss rooms sample CLEAR at elevated boss_p_clear and use boss_clear_horizon
    rng = np.random.default_rng(123)
    cfg = GoalRewardConfig(boss_p_clear=1.0, boss_p_goto_cell=0.0, boss_p_hold=0.0, p_mid_segment_switch=0.0)
    s_boss = _make_snapshot(px_cell=(5, 4), room_clear=False)
    tracker = GoalEpisodeTracker(cfg)
    tracker.reset(s_boss, rng, room_category="boss")
    assert tracker.logical_kind == GoalKind.CLEAR
    tracker.segment_steps = cfg.clear_horizon
    tracker.episode_steps = cfg.clear_horizon
    r = tracker.step(s_boss, s_boss, -0.002, False, False, {"events": 0}, rng, episode_horizon=cfg.boss_clear_horizon)
    assert not r.episode_done  # boss_clear_horizon (420) > clear_horizon (240)

    # CLEAR timeout applies explicit clear_timeout_penalty, and boss clear awards boss_clear_bonus
    tracker.segment_steps = cfg.boss_clear_horizon - 1
    tracker.episode_steps = cfg.boss_clear_horizon - 1
    r_to = tracker.step(s_boss, s_boss, -0.002, False, False, {"events": 0}, rng, episode_horizon=cfg.boss_clear_horizon)
    assert r_to.episode_done and r_to.goal_outcome == "timeout"
    assert r_to.reward <= -cfg.clear_timeout_penalty

    s_boss_clear = _make_snapshot(px_cell=(5, 4), room_clear=True)
    t_bwin = GoalEpisodeTracker(cfg)
    t_bwin.reset(s_boss, rng, forced_kind=GoalKind.CLEAR, forced_style=CombatStyle.STEADY, room_category="boss")
    r_win = t_bwin.step(s_boss, s_boss_clear, 1.0, False, False, {"events": 1}, rng, episode_horizon=cfg.boss_clear_horizon)
    assert r_win.episode_done and r_win.goal_outcome == "success"
    assert r_win.reward >= 1.0 + cfg.boss_clear_bonus + cfg.steady_no_hit_clear_bonus - 0.01


def test_boss_hp_monotonic_damage_shaping_burrow_and_heal_safe():
    def _boss_snap(bhp: float, *, clear: bool = False) -> RoomSnapshot:
        base = _make_snapshot(px_cell=(5, 4), room_clear=clear)
        if clear or bhp <= 0.0:
            enemies = ()
        else:
            enemies = (
                EntityInfo(
                    entity_type=20,
                    variant=0,
                    subtype=0,
                    x=420.0,
                    y=180.0,
                    vx=0.0,
                    vy=0.0,
                    size=25.0,
                    collision_damage=1.0,
                    kind=0,
                    npc_flags=1 | 2 | 4 | 8,
                    boss_hp=bhp,
                ),
            )
        return RoomSnapshot(
            dead=False,
            player=base.player,
            room_id=base.room_id,
            room_clear=clear,
            grid_w=base.grid_w,
            grid_h=base.grid_h,
            walkable=base.walkable,
            doors=base.doors,
            enemies=enemies,
            projectiles=(),
            pickups=(),
            minimap=(),
        )

    rng = np.random.default_rng(77)
    cfg = GoalRewardConfig(
        boss_damage_shaping_scale=2.5,
        boss_stall_grace_steps=2,
        boss_stall_step_penalty=0.01,
        p_mid_segment_switch=0.0,
    )
    assert cfg.boss_clear_horizon == 720
    s100 = _boss_snap(1.0)
    s80 = _boss_snap(0.8)
    s_burrow = _boss_snap(0.0, clear=False)
    s90_heal = _boss_snap(0.9)
    s_done = _boss_snap(0.0, clear=True)

    tr = GoalEpisodeTracker(cfg)
    tr.reset(s100, rng, forced_kind=GoalKind.CLEAR, forced_style=CombatStyle.STEADY, room_category="boss")

    # 20% Boss HP drop -> +0.50 shaping
    r_dmg = tr.step(s100, s80, 0.0, False, False, {"events": 0}, rng, episode_horizon=720)
    assert abs(r_dmg.reward - (0.50 - cfg.steady_clear_step_penalty)) < 1e-4

    # Burrow frame (boss_hp=0, not clear) must NOT grant completion shaping
    r_burrow = tr.step(s80, s_burrow, 0.0, False, False, {"events": 0}, rng, episode_horizon=720)
    assert r_burrow.reward <= 0.0

    # Heal back to 90% then back to 80% must NOT farm extra reward (monotonic watermark stays at 0.8)
    r_heal = tr.step(s_burrow, s90_heal, 0.0, False, False, {"events": 0}, rng, episode_horizon=720)
    r_re80 = tr.step(s90_heal, s80, 0.0, False, False, {"events": 0}, rng, episode_horizon=720)
    assert r_heal.reward <= 0.0
    # 3rd non-damage step exceeds boss_stall_grace_steps=2 -> applies stall penalty
    assert r_re80.reward < -cfg.steady_clear_step_penalty - 0.005

    # Killing boss awards remaining 80% shaping (+2.0) + boss_clear_bonus (+1.5) + no_hit (+0.7)
    r_kill = tr.step(s80, s_done, 1.0, False, False, {"events": 1}, rng, episode_horizon=720)
    assert r_kill.episode_done and r_kill.goal_outcome == "success"
    expected_min = 1.0 + 2.0 + cfg.boss_clear_bonus + cfg.steady_no_hit_clear_bonus - 0.02
    assert r_kill.reward >= expected_min
