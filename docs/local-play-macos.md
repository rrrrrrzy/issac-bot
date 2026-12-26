# 本地游玩指南（macOS 原生 Steam 版 Afterbirth+）

本指南介绍如何在本地 macOS 上直接加载训练好的 M2 / M3 模型（例如 `runs/m3_ppo_v3/best.pt`）操控正版 Steam《以撒的结合：胎衣+》（Afterbirth+）游玩，**不依赖 Linux / AIsaac / Docker**，并且**零侵入保护你的 Steam 云存档**。

---

## 0. Steam 云存档零污染保护说明（务必先看）

本仓库新增的所有本地游玩代码与脚本（`src/local_play/`、`mods/issac_bot_local/`、`scripts/play_local.py`、`scripts/install_local_mod.sh`）遵守以下硬性边界：

- **绝不写入** `~/Library/Application Support/Steam/` 下的任何文件（`userdata/`、`config/` 等）；
- **绝不修改** `~/Library/Application Support/Binding of Isaac Afterbirth+/` 下的 `options.ini` 与 `persistentgamedata*.dat` 存档文件；
- Lua Mod 与 Python 之间仅在临时目录 `/tmp/issac_bot_bridge/` 通过原子 JSON 文件交换帧状态与动作，退出 `play_local.py` 时立即释放所有按键控制权。

为了确保 **游戏本体与 Steam 客户端本身** 也不会把 AI 试玩进度同步到你的云存档，请在启动游戏前手动执行以下保护操作（任选其一，推荐方案 A）：

1. **方案 A（最推荐，物理零云同步）**：
   - 在 Steam 客户端顶部菜单选择 **Steam → 进入离线模式（Go Offline）**；
   - 进入游戏后，选择一个**空存档槽**（例如 Save File 3）开启新局。
2. **方案 B（仅关闭本作云存档）**：
   - 在 Steam 库右键 **The Binding of Isaac: Rebirth → 属性 → 通用**；
   - 关闭 **「在 Steam 云中保留 The Binding of Isaac: Rebirth 的游戏存档」**；
   - 进入游戏后同样建议使用空存档槽（Save File 3）。

> 启动 `scripts/play_local.py` 时会自动执行**只读安全自检**：若检测到本地 `options.ini` 为 `SteamCloud=1` 且 Steam 未处于离线模式，程序会默认拦截启动并给出提示，绝不会静默放行。

---

## 1. 准备本地 Python 环境（macOS）

本地推理只需 **Python 3.11+、`numpy`、`torch`**（不需要安装 Linux 专属的 `isaacrl-abp` / AIsaac）：

```bash
# 如系统只有 Python 3.9，可用 Homebrew 安装 Python 3.12：
brew install python@3.12

cd /Users/bunnyarena/Documents/issac_bot
python3.12 -m venv .venv-local
source .venv-local/bin/activate
pip install --upgrade pip
pip install numpy torch
```

---

## 2. 安装本地桥接 Mod 并配置 Steam 启动参数

### 2.1 安装桥接 Mod

```bash
bash scripts/install_local_mod.sh
# 若希望修改仓库中的 main.lua 后立即生效，可用软链安装：
# bash scripts/install_local_mod.sh --symlink
# 如需卸载：
# bash scripts/install_local_mod.sh --uninstall
```

该脚本只把 `mods/issac_bot_local` 放入 `~/Library/Application Support/Binding of Isaac Afterbirth+ Mods/issac_bot_local`，不触碰任何存档或配置文件。

### 2.2 添加 `--luadebug` 启动参数

由于 Afterbirth+ 默认沙盒禁用了 Lua 的 `io` 模块，需要在 Steam 中为游戏开启 `--luadebug` 以便 Mod 与 `/tmp/issac_bot_bridge/` 通信：

1. 打开 Steam 库，右键 **The Binding of Isaac: Rebirth → 属性 → 通用**；
2. 在 **启动选项（Launch Options）** 中填入：
   ```text
   --luadebug
   ```
3. 启动游戏后，在主菜单进入 **MODS**，确认 `issac_bot_local` 已启用（高亮显示）。

> 提示：游玩完毕后若想恢复纯原版环境，在游戏内 MODS 菜单关闭 `issac_bot_local` 并清空启动选项中的 `--luadebug` 即可。

---

## 3. 运行只读安全自检

```bash
source .venv-local/bin/activate
python3 scripts/play_local.py --check-safety
```

确认输出 `[结论] 云存档保护检查通过。`（若你采用方案 B 在 Steam 属性中关闭了云存档但 `options.ini` 仍显示旧值 `SteamCloud=1`，确认 Steam 属性已关闭后，可在启动时追加 `--allow-online-steam`）。

---

## 4. 启动训练好的模型游玩

先把训练服务器上的模型权重拷到本地（例如 `runs/m3_ppo_v3/best.pt`，`.gitignore` 已忽略 `runs/` 与 `*.pt`）：

```bash
# 示例：从训练服务器拷贝权重
mkdir -p runs/m3_ppo_v3
scp <server>:/share/raoziyang/issac/issac-bot/runs/m3_ppo_v3/best.pt runs/m3_ppo_v3/best.pt
```

### 常用启动命令

```bash
# 1) 全自动跑层模式（Arbiter + M3 RL 战斗 + 脚本宏观自动选门清整层），默认稳健风格
python3 scripts/play_local.py --ckpt runs/m3_ppo_v3/best.pt --mode auto --style steady

# 2) 仅战斗房接管模式（你自己走图、拿道具、买东西；进战斗房模型自动走位射击，清房瞬间交还控制）
python3 scripts/play_local.py --ckpt runs/m3_ppo_v3/best.pt --mode combat --style speedrun

# 3) 联调测试（还没有拷贝 .pt 权重时，先用离线规则基线验证 Mod 桥接与热键）
python3 scripts/play_local.py --policy heuristic --mode combat

# 4) 记录 Arbiter 决策事件日志（用于事后分析）
python3 scripts/play_local.py --ckpt runs/m3_ppo_v3/best.pt --log-events runs/local_events.jsonl
```

> 说明：在 Apple Silicon 上，batch=1 的轻量 GRU 策略在 `cpu` 上通常仅需 **~1–2 ms/步**（无 Metal kernel 启动开销），因此 `--device auto` 默认选 `cpu`；如需强制使用 Apple GPU 可加 `--device mps`。

---

## 5. 实时控制：游戏内热键 & 终端指令

启动后游戏画面左下角会显示一行紧凑状态栏：
`[issac_bot] AUTO | STEADY | COMBAT(3e) (1.2ms)`

### 游戏内热键（无需切出游戏窗口）

| 按键 | 功能 |
|---|---|
| `F6` | 循环切换模式：`AUTO`（全自动跑层）→ `COMBAT`（仅战斗接管）→ `MANUAL`（完全手动） |
| `F7` | 实时切换战斗风格：`STEADY`（稳健躲伤）↔ `SPEEDRUN`（速通压迫） |
| `F8` | **紧急停止 / 立刻手动接管**（立即本地释放全部按键，零延迟） |

> 在任何模式下，AI 只接管移动与射击（`v1` 默认掩码关闭炸弹/主动道具/药丸/丢弃），因此你随时可以自己按 `E` 放炸弹、`Space` 用主动道具、`Q` 吃药丸/卡牌或按 `ESC` 暂停。

### 终端交互指令

在运行 `play_local.py` 的终端里可直接输入并回车：

- `auto` / `combat` / `manual`：切换控制模式
- `steady` / `speedrun`：切换战斗风格
- `clear` / `goto <col> <row>` / `hold` / `cancel`：在战斗中实时下发或取消 M3 目标意图
- `det` / `stoch`：切换贪心推理 / 随机采样
- `status`：查看当前房间数、清房数与平均推理耗时
- `quit`（或 `Ctrl+C`）：立即释放游戏控制权并安全退出

---

## 6. 常见问题

1. **画面显示 `ERROR: add --luadebug in Steam Launch Options`**：
   - 未给游戏配置 `--luadebug`，请按第 2.2 节在 Steam 启动选项中添加 `--luadebug` 并重启游戏。
2. **画面一直显示 `Waiting for play_local.py (/tmp/issac_bot_bridge)`**：
   - 请先运行 `python3 scripts/play_local.py ...`（它会自动创建 `/tmp/issac_bot_bridge`）。随时重开或停止 Python 进程都不会卡死游戏，超时 0.8 秒后会自动释放控制权。
3. **切到终端输入指令时游戏自动暂停**：
   - 这是以撒默认配置 `PauseOnFocusLost=1` 的正常表现；切回游戏窗口即可继续。我们绝不会自动改你的 `options.ini`，如需后台持续运行可由你自行决定是否修改。
4. **为什么只建议用来玩已解锁 Mom 的空存档槽或离线模式**：
   - Afterbirth+ 在启用 Mod 时若当前存档尚未击杀过 Mom，游戏会显示禁用成就图标；使用离线模式 + 独立测试存档槽既不影响主存档也不触碰云同步。
