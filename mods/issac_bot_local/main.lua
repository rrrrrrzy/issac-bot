-- issac_bot_local: Zero-intrusion local Python RL bridge for Afterbirth+ (macOS/Linux/Windows).
--
-- Guarantees:
--   1. NEVER writes to Isaac save files, options.ini, or Steam directories.
--   2. Communicates ONLY via atomic JSON files inside /tmp/issac_bot_bridge (or ISSAC_BOT_IPC_DIR).
--   3. Non-blocking & deadlock-proof: if Python is not running or stops, control immediately
--      returns to the human player without freezing the game.
--   4. In-game hotkeys:
--        F6: Cycle mode (AUTO -> COMBAT -> MANUAL)
--        F7: Toggle style (STEADY <-> SPEEDRUN)
--        F8: Instant emergency MANUAL takeover

local mod = RegisterMod("issac_bot_local", 1)

local HAS_LUADEBUG = (io ~= nil and io.open ~= nil and os ~= nil and os.rename ~= nil)
local IPC_DIR = "/tmp/issac_bot_bridge"
if HAS_LUADEBUG and os.getenv ~= nil then
	local env_dir = os.getenv("ISSAC_BOT_IPC_DIR")
	if env_dir ~= nil and env_dir ~= "" then
		IPC_DIR = env_dir
	end
end

local STATE_PATH = IPC_DIR .. "/state.json"
local STATE_TMP_PATH = IPC_DIR .. "/state.json.tmp"
local ACTION_PATH = IPC_DIR .. "/action.json"

local DECISION_INTERVAL = 4       -- Matches AIsaac 0.2.0 training step size (4 logic frames)
local STALE_FRAME_LIMIT = 24      -- Auto-release control if Python hasn't answered within 24 logic frames (~0.8s)
local SYNC_WAIT_LIMIT_S = 0.012   -- Bounded <=12ms wait for 0-frame synchronous action alignment (skipped when Python offline)
local DOOR_HIDDEN = 7             -- Secret room closed door variant (masked to wall in visible-v3)
local TYPE_BOMB = 4               -- EntityType.ENTITY_BOMBDROP (4)
local MAX_GRID_CELLS = 448        -- 28 x 16 canvas upper bound
local MAX_DOOR_SLOTS = 8

-- Decorative effect variants ignored in visible-v3 when CollisionDamage == 0 and EntityCollisionClass == 0
local V3_DECORATIVE = {
	[2] = true, [3] = true, [4] = true, [5] = true, [7] = true,
	[11] = true, [12] = true, [13] = true, [14] = true, [15] = true,
	[16] = true, [17] = true, [18] = true, [21] = true, [27] = true,
	[33] = true, [35] = true, [38] = true, [41] = true, [43] = true,
	[50] = true, [58] = true, [62] = true, [63] = true, [64] = true,
	[66] = true, [68] = true, [69] = true, [70] = true, [75] = true,
	[77] = true, [79] = true, [80] = true, [85] = true, [86] = true,
	[87] = true, [88] = true, [95] = true, [98] = true, [99] = true,
	[114] = true, [130] = true, [131] = true, [132] = true, [133] = true,
	[135] = true, [140] = true, [145] = true,
}

-- Exact schema_v3.MOVE (0..8) and schema_v3.SHOOT (0..4) -> ButtonAction
local BA = ButtonAction
local MOVE_BUTTONS = {
	[0] = {},
	[1] = { BA.ACTION_UP },
	[2] = { BA.ACTION_UP, BA.ACTION_RIGHT },
	[3] = { BA.ACTION_RIGHT },
	[4] = { BA.ACTION_RIGHT, BA.ACTION_DOWN },
	[5] = { BA.ACTION_DOWN },
	[6] = { BA.ACTION_DOWN, BA.ACTION_LEFT },
	[7] = { BA.ACTION_LEFT },
	[8] = { BA.ACTION_LEFT, BA.ACTION_UP },
}

local SHOOT_BUTTONS = {
	[0] = {},
	[1] = { BA.ACTION_SHOOTUP },
	[2] = { BA.ACTION_SHOOTRIGHT },
	[3] = { BA.ACTION_SHOOTDOWN },
	[4] = { BA.ACTION_SHOOTLEFT },
}

local COMBAT_ACTIONS = {
	[BA.ACTION_LEFT] = true,
	[BA.ACTION_RIGHT] = true,
	[BA.ACTION_UP] = true,
	[BA.ACTION_DOWN] = true,
	[BA.ACTION_SHOOTLEFT] = true,
	[BA.ACTION_SHOOTRIGHT] = true,
	[BA.ACTION_SHOOTUP] = true,
	[BA.ACTION_SHOOTDOWN] = true,
}

local UTILITY_ACTIONS = {
	[BA.ACTION_BOMB] = true,
	[BA.ACTION_ITEM] = true,
	[BA.ACTION_PILLCARD] = true,
	[BA.ACTION_DROP] = true,
}

local MODE_CYCLE = { auto = "combat", combat = "manual", manual = "auto" }

local state = {
	run_id = (HAS_LUADEBUG and os.time ~= nil) and os.time() or 1,
	seq = 0,
	last_sent_frame = -100,
	force_publish = true,

	-- Local hotkey state synced bidirectionally with Python
	mode = "auto",
	style = "steady",
	hotkey_seq = 0,
	req_mode = nil,
	req_style = nil,
	last_hk_f6 = false,
	last_hk_f7 = false,
	last_hk_f8 = false,

	-- Latest action received from Python
	ai_active = false,
	control_utility = false,
	python_connected = false,
	sync_misses = 0,
	last_action_seq = -1,
	last_action_frame = -1000,
	held = {},
	triggered = {},
	status_text = "WAITING FOR PYTHON",
	infer_ms = 0,
	io_error = nil,
}

------------------------------------------------------------------ helpers

local function B(cond)
	return cond and 1 or 0
end

local function try_call(fn, default)
	local ok, val = pcall(fn)
	if ok and val ~= nil then
		return val
	end
	return default
end

local function json_escape(s)
	return (tostring(s)
		:gsub("\\", "\\\\")
		:gsub('"', '\\"')
		:gsub("\n", "\\n")
		:gsub("\r", "\\r")
		:gsub("\t", "\\t"))
end

-- Minimal, fast, zero-dependency JSON encoder (Lua 5.3)
local function json_encode(v)
	local t = type(v)
	if t == "number" then
		if v ~= v or v == math.huge or v == -math.huge then
			return "0"
		end
		if math.type ~= nil and math.type(v) == "integer" then
			return string.format("%d", v)
		end
		return string.format("%.6g", v)
	elseif t == "boolean" then
		return v and "true" or "false"
	elseif t == "string" then
		return '"' .. json_escape(v) .. '"'
	elseif t == "table" then
		local n = #v
		if n > 0 then
			local parts = {}
			for i = 1, n do
				parts[i] = json_encode(v[i])
			end
			return "[" .. table.concat(parts, ",") .. "]"
		end
		if next(v) == nil then
			return "[]"
		end
		local parts = {}
		for k, val in pairs(v) do
			if val ~= nil then
				parts[#parts + 1] = '"' .. json_escape(k) .. '":' .. json_encode(val)
			end
		end
		return "{" .. table.concat(parts, ",") .. "}"
	end
	return "null"
end

-- Fast parser for flat JSON object written by Python FileBridge.write_action
local function parse_action_json(text)
	if type(text) ~= "string" or #text < 2 then
		return nil
	end
	local out = {}
	for k, v in text:gmatch('"([%w_]+)"%s*:%s*(%-?%d+%.?%d*)') do
		out[k] = tonumber(v)
	end
	for k, v in text:gmatch('"([%w_]+)"%s*:%s*(%a+)') do
		if v == "true" then
			out[k] = true
		elseif v == "false" then
			out[k] = false
		end
	end
	for k, v in text:gmatch('"([%w_]+)"%s*:%s*"([^"]*)"') do
		out[k] = v
	end
	if out.seq == nil then
		return nil
	end
	return out
end

local function clear_inputs()
	state.ai_active = false
	state.control_utility = false
	state.held = {}
	state.triggered = {}
end

local function apply_action_payload(act)
	if act == nil then
		return
	end
	if act.mode ~= nil and (state.req_mode == nil or act.mode == state.req_mode) then
		state.mode = act.mode
		if act.mode == state.req_mode then
			state.req_mode = nil
		end
	end
	if act.style ~= nil and (state.req_style == nil or act.style == state.req_style) then
		state.style = act.style
		if act.style == state.req_style then
			state.req_style = nil
		end
	end
	if act.status ~= nil then
		state.status_text = act.status
	end
	if act.infer_ms ~= nil then
		state.infer_ms = act.infer_ms
	end

	-- Respect local emergency MANUAL override immediately
	if state.mode == "manual" or act.active ~= true then
		clear_inputs()
		state.last_action_seq = act.seq or state.last_action_seq
		state.last_action_frame = act.game_frame or state.last_action_frame
		return
	end

	local next_held = {}
	local move_code = math.floor(tonumber(act.move) or 0)
	local shoot_code = math.floor(tonumber(act.shoot) or 0)
	for _, btn in ipairs(MOVE_BUTTONS[move_code] or {}) do
		next_held[btn] = true
	end
	for _, btn in ipairs(SHOOT_BUTTONS[shoot_code] or {}) do
		next_held[btn] = true
	end

	local ctrl_util = (act.control_utility == true)
	if ctrl_util then
		if tonumber(act.bomb) == 1 then next_held[BA.ACTION_BOMB] = true end
		if tonumber(act.item) == 1 then next_held[BA.ACTION_ITEM] = true end
		if tonumber(act.pill) == 1 then next_held[BA.ACTION_PILLCARD] = true end
		if tonumber(act.drop) == 1 then next_held[BA.ACTION_DROP] = true end
	end

	local trig = {}
	for btn, _ in pairs(next_held) do
		if not state.held[btn] then
			trig[btn] = true
		end
	end

	state.held = next_held
	state.triggered = trig
	state.control_utility = ctrl_util
	state.ai_active = true
	state.last_action_seq = act.seq or state.last_action_seq
	state.last_action_frame = act.game_frame or state.last_action_frame
end

local function poll_action_file()
	if not HAS_LUADEBUG then
		return false
	end
	local fh = io.open(ACTION_PATH, "r")
	if fh == nil then
		return false
	end
	local content = fh:read("*a")
	fh:close()
	local act = parse_action_json(content)
	if act ~= nil and (act.seq ~= state.last_action_seq or act.active ~= state.ai_active) then
		apply_action_payload(act)
		if act.seq == state.seq then
			state.python_connected = true
			state.sync_misses = 0
		end
		return true
	end
	return false
end

local function wait_for_sync_action(target_seq)
	if not HAS_LUADEBUG or os.clock == nil or not state.python_connected then
		poll_action_file()
		return
	end
	local deadline = os.clock() + SYNC_WAIT_LIMIT_S
	while os.clock() < deadline do
		poll_action_file()
		if state.last_action_seq == target_seq then
			state.sync_misses = 0
			return
		end
	end
	state.sync_misses = state.sync_misses + 1
	if state.sync_misses >= 2 then
		state.python_connected = false
	end
end

------------------------------------------------------------------ visible-v3 observation

local function tear_range(p)
	local h = try_call(function() return p.TearHeight end, nil)
	if type(h) == "number" and h < 0 then
		return 260.0 * h / -23.75
	end
	return 260.0
end

local function visible_door(d)
	local variant = try_call(function() return d:GetVariant() end, 0)
	if variant == DOOR_HIDDEN and not d:IsOpen() then
		return false
	end
	return true
end

local function build_player(p)
	local pos = p.Position
	local vel = p.Velocity
	local spr = p:GetSprite()
	return {
		x = pos.X,
		y = pos.Y,
		vx = vel.X,
		vy = vel.Y,
		size = p.Size,
		hearts = p:GetHearts(),
		max_hearts = p:GetMaxHearts(),
		soul = p:GetSoulHearts(),
		bone = try_call(function() return p:GetBoneHearts() end, 0),
		eternal = p:GetEternalHearts(),
		golden = p:GetGoldenHearts(),
		extra_lives = p:GetExtraLives(),
		coins = p:GetNumCoins(),
		bombs = p:GetNumBombs(),
		keys = p:GetNumKeys(),
		damage = p.Damage,
		max_fire_delay = p.MaxFireDelay,
		shot_speed = p.ShotSpeed,
		range = tear_range(p),
		move_speed = p.MoveSpeed,
		luck = p.Luck,
		can_fly = B(p.CanFly),
		invulnerable = B(p:GetDamageCooldown() > 0),
		controls = B(p.ControlsEnabled),
		dead = B(p:IsDead()),
		sprite_frame = spr:GetFrame(),
	}
end

local function build_cells_and_doors(room, level)
	local cells = {}
	local hazards = {}
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		if e.Visible and e.Type == 1000 and e.CollisionDamage > 0 then
			hazards[#hazards + 1] = e
		end
	end

	local n_cells = math.min(room:GetGridSize(), MAX_GRID_CELLS)
	for i = 0, n_cells - 1 do
		local pos = room:GetGridPosition(i)
		local coll = room:GetGridCollision(i)
		local g = room:GetGridEntity(i)
		local gt, gv, gs = 0, 0, 0
		if g ~= nil then
			gt = g:GetType()
			if gt == GridEntityType.GRID_DOOR and g:GetVariant() == DOOR_HIDDEN then
				gt = GridEntityType.GRID_WALL
			elseif gt ~= GridEntityType.GRID_NULL and gt ~= GridEntityType.GRID_DECORATION then
				gv = g:GetVariant()
				gs = g.State
			else
				gt = 0
			end
		end
		local pit = (coll == GridCollisionClass.COLLISION_PIT)
		local solid = (coll ~= GridCollisionClass.COLLISION_NONE) and (not pit)
		local destructible = solid and g ~= nil and (g:ToRock() ~= nil or g:ToPoop() ~= nil or g:ToTNT() ~= nil)
		local hazard = (gt == GridEntityType.GRID_SPIKES or gt == GridEntityType.GRID_SPIKES_ONOFF)
		if not hazard then
			for _, hz in ipairs(hazards) do
				if pos:Distance(hz.Position) <= hz.Size + 28.3 then
					hazard = true
					break
				end
			end
		end
		cells[i + 1] = {
			B(room:IsPositionInRoom(pos, 0)),
			coll,
			B(solid),
			B(pit),
			B(destructible),
			B(hazard),
			gt,
			gv,
			gs,
		}
	end

	local doors = {}
	for slot = 0, MAX_DOOR_SLOTS - 1 do
		local d = room:GetDoor(slot)
		if d ~= nil and visible_door(d) then
			local visited, clear = 0, 0
			pcall(function()
				local behind = level:GetRoomByIdx(d.TargetRoomIndex)
				if behind ~= nil and behind.VisitedCount > 0 then
					visited = 1
					clear = behind.Clear and 1 or 0
				end
			end)
			doors[#doors + 1] = {
				slot = slot,
				x = d.Position.X,
				y = d.Position.Y,
				open = B(d:IsOpen()),
				locked = B(d:IsLocked()),
				target = tonumber(d.TargetRoomType) or 0,
				visited = visited,
				clear = clear,
				variant = d:GetVariant(),
				state = d.State,
			}
		end
	end
	return cells, doors
end

local function build_map(level, here)
	local out = {}
	if (level:GetCurses() & 4) ~= 0 then
		return out
	end
	local rooms = level:GetRooms()
	for i = 0, rooms.Size - 1 do
		local r = rooms:Get(i)
		local display, gi = r.DisplayFlags, r.GridIndex
		if display ~= 0 and gi >= 0 and gi < 169 then
			local d = r.Data
			local visited = r.VisitedCount > 0
			local known = visited or ((display & 4) ~= 0)
			out[#out + 1] = {
				gi,
				d.Shape,
				known and d.Type or 0,
				B(visited),
				B(visited and r.Clear),
				B(r.SafeGridIndex == here),
			}
		end
	end
	return out
end

local function build_entities(curses)
	local ents = {}
	for _, e in ipairs(Isaac.GetRoomEntities()) do
		local t = e.Type
		if t ~= 1 and e.Visible and not (t == 1000 and V3_DECORATIVE[e.Variant] and e.CollisionDamage == 0 and e.EntityCollisionClass == 0) then
			local spr = e:GetSprite()
			local npc = (t >= 10 and t < 1000) and e:ToNPC() or nil
			local kind = 0
			local rec = {
				type = t,
				variant = e.Variant,
				subtype = e.SubType,
				x = e.Position.X,
				y = e.Position.Y,
				vx = e.Velocity.X,
				vy = e.Velocity.Y,
				size = e.Size,
				cdmg = e.CollisionDamage,
				sprite_frame = spr:GetFrame(),
				age = e.FrameCount,
				flip_x = B(e.FlipX),
				identity_known = 1,
				npc_flags = 0,
				champion = 0,
				boss_hp = 0,
				height = 0,
				fall = 0,
				scale = 0,
			}

			local anim_name = try_call(function() return spr:GetAnimation() end, nil)
			if type(anim_name) == "string" and anim_name ~= "" then
				rec.anim_name = anim_name
				rec.anm2 = try_call(function() return spr:GetFilename() end, "") or ""
			end

			if t == 2 then
				local x = e:ToTear()
				kind = 1
				if x ~= nil then
					rec.height, rec.fall, rec.scale = x.Height, x.FallingSpeed, x.Scale
				end
			elseif t == 9 then
				local x = e:ToProjectile()
				kind = 2
				if x ~= nil then
					rec.height, rec.fall, rec.scale = x.Height, x.FallingSpeed, x.Scale
				end
			elseif t == 7 then
				kind = 3
			elseif t == TYPE_BOMB then
				kind = 4
			elseif t == 5 then
				kind = 5
				local pk = e:ToPickup()
				rec.price = (pk ~= nil and tonumber(pk.Price)) or 0
				if (curses & 64) ~= 0 and e.Variant == 100 then
					rec.subtype = 0
					rec.identity_known = 0
				end
			elseif t == 8 then
				kind = 7
			elseif t == 3 then
				kind = 8
			elseif t == 1000 then
				kind = 9
			elseif npc ~= nil then
				kind = 6
				local nf = 0
				if e:IsEnemy() then nf = nf + 1 end
				if e:IsVulnerableEnemy() then nf = nf + 2 end
				if e:IsBoss() then
					nf = nf + 4
					if e.MaxHitPoints > 0 then
						rec.boss_hp = e.HitPoints / e.MaxHitPoints
					end
				end
				if e:CanShutDoors() and not e:IsDead() then nf = nf + 8 end
				rec.npc_flags = nf
				rec.champion = try_call(function() return npc:GetChampionColorIdx() + 2 end, 1)
				local poff = try_call(function() return e.PositionOffset end, nil)
				if poff ~= nil and type(poff.Y) == "number" then
					rec.height = poff.Y
				end
			end

			rec.kind = kind
			ents[#ents + 1] = rec
		end
	end
	return ents
end

local function publish_state(game)
	if not HAS_LUADEBUG then
		return
	end
	local room = game:GetRoom()
	local level = game:GetLevel()
	local player = Isaac.GetPlayer(0)
	if room == nil or level == nil or player == nil then
		return
	end

	local g0 = room:GetGridPosition(0)
	local curses = level:GetCurses()
	local here = try_call(function() return level:GetCurrentRoomDesc().SafeGridIndex end, -1)
	local cells, doors = build_cells_and_doors(room, level)

	state.seq = state.seq + 1
	local payload = {
		seq = state.seq,
		run_id = state.run_id,
		frame = game:GetFrameCount(),
		paused = game:IsPaused(),
		origin = { g0.X - 20.0, g0.Y - 20.0 },
		gw = room:GetGridWidth(),
		gh = room:GetGridHeight(),
		room_type = room:GetType(),
		shape = room:GetRoomShape(),
		stage = level:GetStage(),
		curses = curses,
		here = here,
		game_version = 1,
		hotkey_seq = state.hotkey_seq,
		req_mode = state.req_mode,
		req_style = state.req_style,
		player = build_player(player),
		cells = cells,
		doors = doors,
		map = build_map(level, here),
		entities = build_entities(curses),
	}

	local fh, err = io.open(STATE_TMP_PATH, "w")
	if fh == nil then
		state.io_error = "Waiting for play_local.py (" .. tostring(IPC_DIR) .. ")"
		return
	end
	fh:write(json_encode(payload))
	fh:close()
	os.rename(STATE_TMP_PATH, STATE_PATH)
	state.io_error = nil
	state.last_sent_frame = game:GetFrameCount()
end

------------------------------------------------------------------ hotkeys & callbacks

local function check_hotkeys()
	if Input == nil or Keyboard == nil then
		return
	end
	local f6 = Input.IsButtonPressed(Keyboard.KEY_F6, 0)
	if f6 and not state.last_hk_f6 then
		state.mode = MODE_CYCLE[state.mode] or "auto"
		state.req_mode = state.mode
		state.hotkey_seq = state.hotkey_seq + 1
		if state.mode == "manual" then
			clear_inputs()
			state.status_text = "MANUAL (F6)"
		end
		state.force_publish = true
	end
	state.last_hk_f6 = f6

	local f7 = Input.IsButtonPressed(Keyboard.KEY_F7, 0)
	if f7 and not state.last_hk_f7 then
		state.style = (state.style == "steady") and "speedrun" or "steady"
		state.req_style = state.style
		state.hotkey_seq = state.hotkey_seq + 1
		state.force_publish = true
	end
	state.last_hk_f7 = f7

	local f8 = Input.IsButtonPressed(Keyboard.KEY_F8, 0)
	if f8 and not state.last_hk_f8 then
		state.mode = "manual"
		state.req_mode = "manual"
		state.hotkey_seq = state.hotkey_seq + 1
		clear_inputs()
		state.status_text = "MANUAL (F8 STOP)"
		state.force_publish = true
	end
	state.last_hk_f8 = f8
end

mod:AddCallback(ModCallbacks.MC_POST_GAME_STARTED, function(_, _is_continued)
	state.run_id = state.run_id + 1
	state.seq = 0
	state.last_sent_frame = -100
	state.last_action_seq = -1
	state.last_action_frame = -1000
	state.force_publish = true
	clear_inputs()
end)

mod:AddCallback(ModCallbacks.MC_POST_NEW_ROOM, function()
	state.force_publish = true
end)

mod:AddCallback(ModCallbacks.MC_POST_UPDATE, function()
	local game = Game()
	local frame = game:GetFrameCount()

	-- Triggered flags are edge-triggered for 1 logic tick only
	state.triggered = {}

	-- Poll for freshly written Python action
	poll_action_file()

	-- Fail-safe: release control automatically if Python stopped responding
	if state.ai_active and (frame - state.last_action_frame) > STALE_FRAME_LIMIT then
		clear_inputs()
		state.status_text = "WAITING FOR PYTHON (STALE)"
	end

	-- Publish visible-v3 observation every DECISION_INTERVAL logic frames (or immediately on room/hotkey change)
	if state.force_publish or (frame - state.last_sent_frame) >= DECISION_INTERVAL then
		state.force_publish = false
		publish_state(game)
		-- Bounded short spin (<=12ms when Python is connected) for 0-frame synchronous alignment
		wait_for_sync_action(state.seq)
	end
end)

mod:AddCallback(ModCallbacks.MC_INPUT_ACTION, function(_, entity, hook, action)
	if not state.ai_active or state.mode == "manual" then
		return nil
	end
	if entity == nil then
		return nil
	end
	local player = entity:ToPlayer()
	if player == nil then
		return nil
	end
	local p0 = Isaac.GetPlayer(0)
	if p0 ~= nil and player.Index ~= p0.Index then
		return nil
	end

	local controlled = COMBAT_ACTIONS[action] or (state.control_utility and UTILITY_ACTIONS[action])
	if not controlled then
		return nil
	end

	if hook == InputHook.IS_ACTION_PRESSED then
		return state.held[action] == true
	elseif hook == InputHook.IS_ACTION_TRIGGERED then
		return state.triggered[action] == true
	elseif hook == InputHook.GET_ACTION_VALUE then
		return state.held[action] and 1.0 or 0.0
	end
	return nil
end)

mod:AddCallback(ModCallbacks.MC_POST_RENDER, function()
	check_hotkeys()
	poll_action_file()

	local x, y = 14, 212
	if not HAS_LUADEBUG then
		Isaac.RenderText("[issac_bot] ERROR: add --luadebug in Steam Launch Options", x, y, 1.0, 0.3, 0.3, 0.95)
		return
	end

	if state.io_error ~= nil then
		Isaac.RenderText("[issac_bot] " .. state.io_error, x, y, 1.0, 0.85, 0.3, 0.9)
	else
		local r, g, b = 0.75, 0.75, 0.75
		if state.mode == "manual" then
			r, g, b = 1.0, 0.85, 0.3
		elseif state.ai_active then
			r, g, b = 0.35, 1.0, 0.45
		end
		local ms_txt = state.infer_ms > 0 and string.format(" (%.1fms)", state.infer_ms) or ""
		Isaac.RenderText("[issac_bot] " .. tostring(state.status_text) .. ms_txt, x, y, r, g, b, 0.92)
	end
	Isaac.RenderText("F6:Mode  F7:Style  F8:Manual", x, y + 11, 0.8, 0.8, 0.8, 0.65)
end)
