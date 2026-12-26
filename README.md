# issac-bot

《以撒的结合》AI 项目：**可干预的战斗 RL 策略 + LLM 宏观运营层**。

- 战斗层：强化学习策略（PPO），只负责逐帧的走位与射击（move × shoot）。
- 宏观层：LLM agent，在房间边界/清房后做运营决策（去哪个房间、在哪炸隐藏房、买什么等），以低频"意图"驱动战斗层。
- 仲裁层：按动作头分配控制权，支持意图/掩码/硬抢占，所有干预事件写入确定性回放。

完整设计与里程碑见 [PLAN.md](PLAN.md)。

## 当前状态

- 已完成：
  - 方案设计（[PLAN.md](PLAN.md)）与无头离线 Steam 运维脚本（[docs/env-setup.md](docs/env-setup.md)）
  - **M0 环境验证**：AIsaac 0.2.0 离线自检 + 真机 `smoke.py` + 吞吐/延迟基准（8 进程并行 12,187 logic frames/s ≈ 406× 实时）
  - **M1 仲裁层契约**：`src/arbiter/` 四态状态机、干预协议、动作头掩码合成、JSONL + ABPS 确定性回放、20 项单测与真机多房闭环 Demo（`bash scripts/run_m1.sh`）
  - **M2 战斗基线**：`src/combat/` 纯公开 `visible-v3` 编码器、Entity-Attention + 9×9 Local CNN + GRU 因子化策略（`move 9 × shoot 5`）、多进程 GPU PPO 训练器与 holdout 评测管线；60 万步初版基线在 33 个未见 holdout 战斗房达到 **81.8% 清房率**（`easy` 83.3% / 零样本 `hard` 80.0%，远超 Random 的 15.2%），并已直接接入 M1 `Arbiter` 跑通真机多房闭环与跨进程重放校验（`bash scripts/run_m2.sh`）
  - **M3 目标条件化**：`src/combat/goals.py`、`src/combat/room_catalog.py`、`src/combat/ppo_m3.py`、`src/combat/eval_m3.py` 实现全房 `16×28` 视野 `canvas_cnn`、完整敌人分型与前摇编码（`type / variant / kind / anim_id / champion / height / fall / sprite_frame / flip_x`）、1,022 真实 AB+ 房型目录（普通 1×1、2×1/1×2/2×2 大房、全部 13 种 Basement Boss 与 7 大罪/Super/Krampus Miniboss）+ `GotoRoomSlot` 自愈在线加载、`clear / goto_cell / hold` 目标引擎与 BFS 测地势能 shaping、无截断按 slot 轮换、单调 `boss_hp` 进度 shaping、以及 `steady` 稳健 / `speedrun` 速通单模型双风格条件化与 Boss HP 课程训练；最终定版（`runs/m3_ppo_v4/best.pt`，500 万步专项强化，~1,050 env_sps）在 205 个未见真实房型上（裸装 3 心禁炸弹）：普通 1×1 达 **79.2%（`speedrun` 无伤 62.5%、0% 死亡、52.1 步，较 `steady` 67.6 步提速 23%）**、2×1/1×2/2×2 大房达 **58.3%（0% 死亡、无伤 37.5%）**、满血 Miniboss 达 **56.2%（无伤 37.5%）**、满血 Boss 达 **55.6%（`speedrun`，22.2% 零伤击杀）/ 50.0%（`steady`）**，`hold` 达 **91.7%（zone 94.7%）**、中途改 goal 转向到达率 **95.8%**、`goto_cell` 达 **79.2%（战斗）/ 83.3%（空大房）**，反事实测试验证相同条件下切换敌人变体可直接改变贪心动作（`BoomFly vs RedBoomFly` `move_tv=47.1%`、`Monstro_ground vs Monstro_air` `move_tv=21.2%`），并 153 步跑通 M1 `Arbiter` 真机多房闭环与跨进程 ABPS 回放校验（`bash scripts/run_m3.sh`）
- 下一步：**M4 干预系统**（掩码动态切换、超时升级链路、远程/人类硬抢占接口、完整干预事件回放 Demo）或直接推进 **M5 LLM 宏观层接入**。

## 本地游玩（macOS 原生 Afterbirth+）

支持在本地 macOS 上直接加载训练好的 M2 / M3 模型（`.pt`）游玩 Steam 原生 Afterbirth+，通过 Lua 桥接 Mod（`mods/issac_bot_local`）+ 独立 Python 推理桥（`src/local_play/`、`scripts/play_local.py`）运行，不依赖 Linux 版 AIsaac，且**绝不修改 Steam 配置与云存档**（内置只读云存档安全自检、游戏内 `F6` 切换全自动/仅战斗/手动、`F7` 切换 `steady`/`speedrun`、`F8` 一键紧急接管）。

完整安装与云存档零污染操作步骤见 [docs/local-play-macos.md](docs/local-play-macos.md)。

## 已定决策

| 项 | 决定 |
|---|---|
| 游戏版本 | 先用 Afterbirth+ v1.06.T1（Linux x86-64，Steam build 22878971），后期再迁移 Repentance+ |
| 宏观层 | 先做 LLM agent |
| 运行/训练环境 | 无头 Linux 服务器（Xvfb + Mesa；Docker） |
| 战斗层 v1 范围 | 只学 move × shoot；炸弹/主动道具等由宏观层/仲裁层持有 |
| 环境基座 | AIsaac SDK 0.2.0（`isaacrl-abp`），训练器参考 0.1.0 的 `GpuMaskablePPO` 移植或自写 |

## 参考

- [Lceoliu/AIsaac](https://github.com/Lceoliu/AIsaac)（环境基座，GPL-3.0；本仓库不包含任何游戏资产）
- 其他以撒 RL 环境：[Scalcaneo/isaac-rl](https://github.com/Scalcaneo/isaac-rl)、[Sepzie/binding-of-ai](https://github.com/Sepzie/binding-of-ai)、[rufusrock/isaac-rl-agent](https://github.com/rufusrock/isaac-rl-agent)

## 注意

- 需要自有正版 Afterbirth+ 副本；游戏文件只放在服务器/本地，不提交进本仓库。
- 本仓库不包含游戏资产或 AIsaac 源码；AIsaac 后续以固定 commit 引入（见 PLAN.md 的目录结构）。
