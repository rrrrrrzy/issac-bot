"""Offline unit tests for macOS local play: schema_v3 compat, v3_builder, FileBridge,
LocalPlayController (AUTO/COMBAT_ONLY/MANUAL + hotkeys + styles), and read-only Steam Cloud safety."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from arbiter import CombatStyle, GoalIntent, GoalKind, RoomType, decode_v3_dict
from arbiter._schema_v3 import V3, action_code, action_of_code
from arbiter.stubs import HeuristicCombatPolicy
from local_play import (
    ControlMode,
    FileBridge,
    LocalPlayController,
    build_v3_frame,
    check_local_safety,
    format_safety_report,
    hash_anim_id,
)

try:
    import torch
    from combat.obs_encoder import encode_v3_dict
    from combat.policy import CombatPolicy, PolicyConfig
    from combat.policy_adapter import RLCombatPolicy

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _make_lua_raw_frame(
    *,
    seq: int = 1,
    run_id: int = 100,
    frame: int = 40,
    px_world: float = 280.0,
    py_world: float = 300.0,
    clear: int = 0,
    enemies: list[dict] | None = None,
    rocks: list[tuple[int, int]] | None = None,
    curses: int = 0,
    controls: int = 1,
    dead: int = 0,
    paused: bool = False,
    hotkey_seq: int = 0,
    req_mode: str | None = None,
    req_style: str | None = None,
) -> dict:
    gw, gh = 15, 9
    ox, oy = 40.0, 120.0
    rock_set = set(rocks or [])
    cells = []
    for r in range(gh):
        for c in range(gw):
            inside = 1 if (1 <= c <= gw - 2 and 1 <= r <= gh - 2) else 0
            if (c, r) in rock_set:
                cells.append([1, 3, 1, 0, 1, 0, 2, 0, 1])
            elif inside:
                cells.append([1, 0, 0, 0, 0, 0, 0, 0, 0])
            else:
                cells.append([0, 4, 1, 0, 0, 0, 15, 0, 0])

    doors = [
        {
            "slot": 2,
            "x": ox + 14.5 * 40.0,
            "y": oy + 4.5 * 40.0,
            "open": 1 if clear else 0,
            "locked": 0,
            "target": int(RoomType.DEFAULT),
            "visited": 0,
            "clear": 0,
            "variant": 0,
            "state": 2 if clear else 1,
        }
    ]

    if enemies is None and not clear:
        enemies = [
            {
                "type": 20,  # Monstro
                "variant": 0,
                "subtype": 0,
                "x": ox + 400.0,
                "y": oy + 180.0,
                "vx": -1.5,
                "vy": 0.2,
                "size": 24.0,
                "cdmg": 1.0,
                "sprite_frame": 12,
                "age": 30,
                "flip_x": 1,
                "kind": 6,  # raw Lua npc -> wire ENTITY_KIND["npc"] == 7
                "npc_flags": 1 | 2 | 4 | 8,
                "champion": 5,
                "boss_hp": 0.75,
                "height": -48.0,
                "fall": 0.0,
                "anim_name": "JumpUp",
                "anm2": "gfx/020.000_monstro.anm2",
            }
        ]

    raw = {
        "seq": seq,
        "run_id": run_id,
        "frame": frame,
        "paused": paused,
        "origin": [ox, oy],
        "gw": gw,
        "gh": gh,
        "room_type": int(RoomType.DEFAULT),
        "shape": 1,
        "stage": 1,
        "curses": curses,
        "here": 84,
        "game_version": 1,
        "hotkey_seq": hotkey_seq,
        "player": {
            "x": px_world,
            "y": py_world,
            "vx": 0.5,
            "vy": 0.0,
            "size": 10.0,
            "hearts": 6.0,
            "max_hearts": 6.0,
            "soul": 2.0,
            "coins": 3,
            "bombs": 1,
            "keys": 1,
            "damage": 3.5,
            "max_fire_delay": 10.0,
            "shot_speed": 1.0,
            "range": 260.0,
            "move_speed": 1.0,
            "can_fly": 0,
            "invulnerable": 0,
            "controls": controls,
            "dead": dead,
            "sprite_frame": 4,
        },
        "cells": cells,
        "doors": doors,
        "map": [[84, 1, 1, 1, clear, 1]],
        "entities": enemies or [],
    }
    if req_mode is not None:
        raw["req_mode"] = req_mode
    if req_style is not None:
        raw["req_style"] = req_style
    return raw


def test_schema_v3_compat_bijection_and_constants():
    assert V3.CANVAS_H == 16 and V3.CANVAS_W == 28 and V3.CELL == 40
    assert V3.ENTITY_KIND["npc"] == 7
    assert V3.ENTITY_KIND["projectile"] == 3
    assert V3.ENTITY_KIND["tear"] == 2
    assert V3.ENTITY_KIND["pickup"] == 6
    seen = set()
    for code in range(720):
        heads = action_of_code(code)
        assert action_code(*heads) == code
        seen.add(heads)
    assert len(seen) == 720


def test_v3_builder_decodes_terrain_doors_minimap_entities_and_curses():
    raw = _make_lua_raw_frame(clear=0, rocks=[(8, 4)])
    v3 = build_v3_frame(raw)
    assert v3["canvas"].shape == (16, 28, 5)
    assert v3["minimap"].shape == (169,)
    assert v3["P"].shape == (1, 192)
    assert v3["E"].shape == (1, 64)

    snap = decode_v3_dict(v3)
    assert not snap.dead
    assert snap.player is not None
    # World (280, 300) - origin (40, 120) = canvas (240, 180) -> cell (6, 4)
    assert abs(snap.player.x - 240.0) < 1e-4
    assert abs(snap.player.y - 180.0) < 1e-4
    assert (snap.player.col, snap.player.row) == (6, 4)
    assert not snap.walkable[4, 8]  # rock cell
    assert snap.walkable[4, 6]      # player interior cell
    assert snap.in_combat is True
    assert len(snap.enemies) == 1
    assert snap.enemies[0].entity_type == 20
    assert snap.enemies[0].kind == V3.ENTITY_KIND["npc"]
    assert abs(snap.enemies[0].boss_hp - 0.75) < 1e-4
    assert len(snap.doors) == 1 and (snap.doors[0].col, snap.doors[0].row) == (14, 4)
    assert hash_anim_id("gfx/020.000_monstro.anm2", "JumpUp") > 0

    # Curse of the Unknown (bit 3 = 8) hides health values
    v3_unknown = build_v3_frame(_make_lua_raw_frame(curses=8))
    snap_unknown = decode_v3_dict(v3_unknown)
    assert snap_unknown.player is not None
    assert snap_unknown.player.hearts == 0.0 and snap_unknown.player.soul == 0.0


def test_file_bridge_atomic_roundtrip_and_session_restart(tmp_path: Path):
    bridge = FileBridge(tmp_path / "ipc")
    assert bridge.read_state() is None

    bridge.state_path.write_text(json.dumps({"seq": 1, "run_id": 10, "frame": 4}), encoding="utf-8")
    s1 = bridge.read_state()
    assert s1 is not None and s1["seq"] == 1
    assert bridge.read_state() is None  # duplicate seq ignored

    bridge.state_path.write_text(json.dumps({"seq": 25, "run_id": 10, "frame": 100}), encoding="utf-8")
    s2 = bridge.read_state()
    assert s2 is not None and s2["seq"] == 25

    # Game relaunched with same run_id and low seq
    bridge.state_path.write_text(json.dumps({"seq": 1, "run_id": 10, "frame": 4}), encoding="utf-8")
    s3 = bridge.read_state()
    assert s3 is not None and s3["seq"] == 1

    bridge.write_action({"seq": 1, "active": True, "move": 3, "shoot": 2})
    act = json.loads(bridge.action_path.read_text(encoding="utf-8"))
    assert act["active"] is True and act["move"] == 3 and act["shoot"] == 2

    bridge.write_inactive(seq=1, game_frame=4, status="STOPPED")
    act_off = json.loads(bridge.action_path.read_text(encoding="utf-8"))
    assert act_off["active"] is False and act_off["move"] == 0 and act_off["shoot"] == 0


def test_local_controller_modes_hotkeys_and_safeties():
    ctrl = LocalPlayController(HeuristicCombatPolicy(), mode=ControlMode.AUTO, style=CombatStyle.STEADY)

    # 1) AUTO mode in combat -> active=True, shoots right at enemy, utility heads remain 0
    act_c, _ = ctrl.process_raw_state(_make_lua_raw_frame(seq=1, frame=4, clear=0))
    assert act_c["active"] is True
    assert act_c["shoot"] == 2  # enemy is directly right
    assert (act_c["bomb"], act_c["item"], act_c["pill"], act_c["drop"]) == (0, 0, 0, 0)

    # 2) AUTO mode room cleared -> MACRO picks unvisited right door and moves right
    act_m, notices = ctrl.process_raw_state(_make_lua_raw_frame(seq=2, frame=8, clear=1, enemies=[]))
    assert act_m["active"] is True
    assert act_m["move"] == 3  # RIGHT toward door (14, 4)
    assert any("room cleared" in n for n in notices)

    # 3) In-game hotkey switches to COMBAT_ONLY + SPEEDRUN -> clear room immediately releases to human
    act_co_clear, notices_hk = ctrl.process_raw_state(
        _make_lua_raw_frame(
            seq=3, frame=12, clear=1, enemies=[], hotkey_seq=1, req_mode="combat", req_style="speedrun"
        )
    )
    assert ctrl.mode == ControlMode.COMBAT_ONLY
    assert ctrl.style == CombatStyle.SPEEDRUN
    assert act_co_clear["active"] is False
    assert "CLEAR->HUMAN" in act_co_clear["status"]
    assert len(notices_hk) == 2

    # 4) COMBAT_ONLY in combat room -> takes over move & shoot again
    act_co_fight, _ = ctrl.process_raw_state(_make_lua_raw_frame(seq=4, frame=16, clear=0, hotkey_seq=1))
    assert act_co_fight["active"] is True and act_co_fight["shoot"] == 2

    # 5) MANUAL hotkey -> releases immediately
    act_man, _ = ctrl.process_raw_state(
        _make_lua_raw_frame(seq=5, frame=20, clear=0, hotkey_seq=2, req_mode="manual")
    )
    assert ctrl.mode == ControlMode.MANUAL
    assert act_man["active"] is False

    # 6) Controls disabled / paused -> always releases even in AUTO
    ctrl.set_mode(ControlMode.AUTO)
    act_pause, _ = ctrl.process_raw_state(_make_lua_raw_frame(seq=6, frame=24, clear=0, paused=True, hotkey_seq=2))
    assert act_pause["active"] is False
    act_noctrl, _ = ctrl.process_raw_state(_make_lua_raw_frame(seq=7, frame=28, clear=0, controls=0, hotkey_seq=2))
    assert act_noctrl["active"] is False


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
def test_local_controller_end_to_end_with_saved_rl_checkpoint(tmp_path: Path):
    torch.manual_seed(0)
    policy = CombatPolicy(PolicyConfig(hidden_dim=64, entity_dim=32, use_gru=True, use_aux_nav=True))
    ckpt_path = tmp_path / "dummy_m3.pt"
    torch.save(
        {
            "policy_config": policy.config.to_dict(),
            "policy_state_dict": policy.state_dict(),
            "global_steps": 12345,
        },
        ckpt_path,
    )

    rl_combat = RLCombatPolicy.from_checkpoint(ckpt_path, device="cpu", deterministic=True)
    ctrl = LocalPlayController(rl_combat, mode=ControlMode.AUTO, style=CombatStyle.SPEEDRUN, record_events=True)

    raw_combat = _make_lua_raw_frame(seq=1, frame=4, clear=0)
    enc = encode_v3_dict(build_v3_frame(raw_combat), goal=GoalIntent(kind=GoalKind.CLEAR, style=CombatStyle.SPEEDRUN))
    assert enc.entity_mask[0]
    assert enc.entity_kind[0] == V3.ENTITY_KIND["npc"]
    assert enc.entity_anim[0] > 0
    assert enc.goal[2] == 1.0  # speedrun bit

    act, _ = ctrl.process_raw_state(raw_combat)
    assert act["active"] is True
    assert 0 <= act["move"] < 9 and 0 <= act["shoot"] < 5
    assert ctrl.event_log is not None and len(ctrl.event_log.records) == 1


def test_safety_check_strictly_readonly_and_guards_steam_cloud(tmp_path: Path):
    data_dir = tmp_path / "Binding of Isaac Afterbirth+"
    mods_dir = tmp_path / "Binding of Isaac Afterbirth+ Mods"
    steam_dir = tmp_path / "Steam"
    data_dir.mkdir()
    (mods_dir / "issac_bot_local").mkdir(parents=True)
    (mods_dir / "issac_bot_local" / "main.lua").write_text("-- ok\n", encoding="utf-8")
    (steam_dir / "config").mkdir(parents=True)

    ini_path = data_dir / "options.ini"
    vdf_path = steam_dir / "config" / "loginusers.vdf"

    ini_cloud_on = "[Options]\nSteamCloud=1\nEnableMods=1\nPauseOnFocusLost=0\n"
    vdf_online = '"users"\n{\n  "76561198000000001"\n  {\n    "MostRecent" "1"\n    "WantsOfflineMode" "0"\n  }\n}\n'
    ini_path.write_text(ini_cloud_on, encoding="utf-8")
    vdf_path.write_text(vdf_online, encoding="utf-8")

    # 1) Cloud ON + Steam Online -> BLOCKED, and files untouched
    rep_block = check_local_safety(isaac_data_dir=data_dir, isaac_mods_dir=mods_dir, steam_dir=steam_dir)
    assert not rep_block.ready_to_play
    assert not rep_block.cloud_safe
    assert rep_block.mod_installed
    assert "安全拦截" in format_safety_report(rep_block)
    assert ini_path.read_text(encoding="utf-8") == ini_cloud_on
    assert vdf_path.read_text(encoding="utf-8") == vdf_online

    # 2) Cloud ON + Steam Offline -> SAFE
    vdf_offline = vdf_online.replace('"WantsOfflineMode" "0"', '"WantsOfflineMode" "1"')
    vdf_path.write_text(vdf_offline, encoding="utf-8")
    rep_offline = check_local_safety(isaac_data_dir=data_dir, isaac_mods_dir=mods_dir, steam_dir=steam_dir)
    assert rep_offline.ready_to_play and rep_offline.cloud_safe

    # 3) Cloud OFF + Steam Online -> SAFE
    vdf_path.write_text(vdf_online, encoding="utf-8")
    ini_path.write_text("[Options]\nSteamCloud=0\nEnableMods=1\n", encoding="utf-8")
    rep_cloud_off = check_local_safety(isaac_data_dir=data_dir, isaac_mods_dir=mods_dir, steam_dir=steam_dir)
    assert rep_cloud_off.ready_to_play and rep_cloud_off.cloud_safe


def test_install_local_mod_script_and_lua_static_checks(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    lua_text = (repo_root / "mods" / "issac_bot_local" / "main.lua").read_text(encoding="utf-8")
    lua_code = "\n".join(line for line in lua_text.splitlines() if not line.lstrip().startswith("--"))
    # Ensure we never use regex `|` alternation inside Lua gmatch patterns
    assert "(true|false)" not in lua_code
    assert "options.ini" not in lua_code
    assert "persistentgamedata" not in lua_code

    mods_dir = tmp_path / "mods_target"
    res_inst = subprocess.run(
        ["bash", str(repo_root / "scripts" / "install_local_mod.sh"), "--mods-dir", str(mods_dir)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (mods_dir / "issac_bot_local" / "main.lua").is_file()
    assert (mods_dir / "issac_bot_local" / "metadata.xml").is_file()
    assert "绝不修改" in res_inst.stdout

    subprocess.run(
        ["bash", str(repo_root / "scripts" / "install_local_mod.sh"), "--mods-dir", str(mods_dir), "--uninstall"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert not (mods_dir / "issac_bot_local").exists()


def test_local_macro_collects_hearts_pedestals_and_avoids_shop_and_combat_stall():
    ctrl = LocalPlayController(HeuristicCombatPolicy(), mode=ControlMode.AUTO, style=CombatStyle.SPEEDRUN)
    assert ctrl.arbiter.config.combat_stall_timeout_frames == 0

    # 1) Injured player in cleared room with red heart at cell (10, 4) -> navigates to pickup first
    red_heart = {
        "type": 5, "variant": 10, "subtype": 1,
        "x": 40.0 + 10.5 * 40.0, "y": 120.0 + 4.5 * 40.0,
        "vx": 0.0, "vy": 0.0, "size": 12.0, "cdmg": 0.0,
        "sprite_frame": 0, "age": 10, "flip_x": 0, "kind": 5,
        "npc_flags": 0, "champion": 0, "boss_hp": 0.0, "height": 0.0, "fall": 0.0, "price": 0,
    }
    raw_injured = _make_lua_raw_frame(seq=1, frame=4, clear=1, enemies=[red_heart])
    raw_injured["player"]["hearts"] = 4.0  # injured (max 6)
    act, _ = ctrl.process_raw_state(raw_injured)
    assert act["active"] is True
    assert ctrl.arbiter.active_goal is not None
    assert ctrl.arbiter.active_goal.kind == GoalKind.GOTO_CELL
    assert ctrl.arbiter.active_goal.target == (10, 4)

    # 2) Full HP player ignores red heart and picks door instead
    ctrl2 = LocalPlayController(HeuristicCombatPolicy(), mode=ControlMode.AUTO)
    raw_full = _make_lua_raw_frame(seq=1, frame=4, clear=1, enemies=[red_heart])
    raw_full["player"]["hearts"] = 6.0
    ctrl2.process_raw_state(raw_full)
    assert ctrl2.arbiter.active_goal is not None
    assert ctrl2.arbiter.active_goal.kind == GoalKind.GOTO_DOOR

    # 3) Treasure room pedestal item is collected automatically, whereas Shop room skips paid pickups
    pedestal = dict(red_heart, variant=100, subtype=12)  # Magic Mushroom
    ctrl3 = LocalPlayController(HeuristicCombatPolicy(), mode=ControlMode.AUTO)
    raw_treasure = _make_lua_raw_frame(seq=1, frame=4, clear=1, enemies=[pedestal])
    raw_treasure["room_type"] = int(RoomType.TREASURE)
    ctrl3.process_raw_state(raw_treasure)
    assert ctrl3.arbiter.active_goal is not None
    assert ctrl3.arbiter.active_goal.kind == GoalKind.GOTO_CELL
    assert ctrl3.arbiter.active_goal.target == (10, 4)

    ctrl4 = LocalPlayController(HeuristicCombatPolicy(), mode=ControlMode.AUTO)
    raw_shop = _make_lua_raw_frame(seq=1, frame=4, clear=1, enemies=[dict(red_heart, variant=20, subtype=1, price=5)])
    raw_shop["room_type"] = int(RoomType.SHOP)
    ctrl4.process_raw_state(raw_shop)
    assert ctrl4.arbiter.active_goal is not None
    assert ctrl4.arbiter.active_goal.kind == GoalKind.GOTO_DOOR

    # 4) Long combat (> 500 frames) does NOT trigger combat_stall ESCALATE freeze
    ctrl5 = LocalPlayController(HeuristicCombatPolicy(), mode=ControlMode.AUTO)
    ctrl5.process_raw_state(_make_lua_raw_frame(seq=1, frame=4, clear=0))
    act_long, _ = ctrl5.process_raw_state(_make_lua_raw_frame(seq=2, frame=600, clear=0))
    assert act_long["active"] is True
    assert "ESCALATE" not in act_long["status"]


def test_cleared_room_with_lit_fireplaces_nf1_switches_to_macro_and_avoids_fire():
    # Exact real AB+ fireplace signature: type=33, kind=6 (npc), npc_flags=1 (IsEnemy=true), cdmg=1.0
    lit_fire = {
        "type": 33, "variant": 0, "subtype": 0,
        "x": 40.0 + 8.5 * 40.0, "y": 120.0 + 4.5 * 40.0,
        "vx": 0.0, "vy": 0.0, "size": 16.0, "cdmg": 1.0,
        "sprite_frame": 0, "age": 100, "flip_x": 0, "kind": 6,
        "npc_flags": 1, "champion": 1, "boss_hp": 0.0, "height": 0.0, "fall": 0.0,
    }
    raw = _make_lua_raw_frame(seq=1, frame=40, clear=1, enemies=[lit_fire])
    v3 = build_v3_frame(raw)
    snap = decode_v3_dict(v3)
    assert snap.room_clear is True
    assert len(snap.enemies) == 0
    assert snap.in_combat is False
    # Lit fireplace cell (col=8, row=4) must be blocked in walkable so BFS walks around it
    assert not snap.walkable[4, 8]

    ctrl = LocalPlayController(HeuristicCombatPolicy(), mode=ControlMode.AUTO, style=CombatStyle.SPEEDRUN)
    act, _ = ctrl.process_raw_state(raw)
    assert act["active"] is True
    assert "MACRO" in act["status"]
    assert "COMBAT" not in act["status"]
    assert ctrl.arbiter.active_goal is not None
    assert ctrl.arbiter.active_goal.kind == GoalKind.GOTO_DOOR

    if HAS_TORCH:
        enc = encode_v3_dict(v3)
        assert enc.canvas[4, 4, 8] == 1.0   # hazard
        assert enc.canvas[12, 4, 8] == 1.0  # env_hazard_map
        assert enc.canvas[1, 4, 8] == 1.0   # solid
        assert enc.canvas[7, 4, 8] == 0.0   # non-walkable
        assert enc.canvas[10, 4, 8] == 0.0  # NOT rasterized as combat enemy
        assert enc.entities[0, 29] == 1.0   # is_env_hazard == 1.0
        assert enc.aim_label == 0           # do not aim at fireplace

