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
  - **M3 目标条件化**：`src/combat/goals.py`、`src/combat/room_catalog.py`、`src/combat/ppo_m3.py`、`src/combat/eval_m3.py` 实现全房 `16×28`（13 通道：含敌/弹/环境火堆光栅化）`canvas_cnn` + 零下采样 `7×7` 玩家中心 `local_cnn`、30 维实体编码（含显式 `los_clear` 视线与 `is_env_hazard` 火堆/地刺标记，移除未训练的 `anim_emb`）、`los_clear` 过滤 `aim_label`、窄房/L 型房真实行/列连续边界四向墙距、1,022 真实 AB+ 房型目录（加权覆盖窄房/L 型/拥挤房/13 种 Basement Boss/Miniboss）+ 5 维基础属性随机化 + 35% 残血开局 + 低伤/无伤重权选优；定版 **M3 v5**（`runs/m3_ppo_v5/best.pt`，500 万步跨架构热启动强化）在 205 个未见真实房型上（裸装 3 心禁炸弹）：普通 1×1 达 **83.3%（`speedrun` 无伤 66.7%、0% 死亡、提速 11%）/ 79.2%（`steady` 掉血仅 0.29、0% 死亡）**、2×1/1×2/2×2 大房达 **62.5%（0% 死亡、无伤 54.2%、掉血仅 0.12–0.54）**、满血 Miniboss 达 **75.0%（`speedrun`）/ 62.5%（`steady` 无伤 43.8%，死亡仅 6.2%）**、满血 Boss 达 **66.7%（`speedrun` 12/18，22.2% 零伤）/ 61.1%（`steady` 11/18）**；全房空大房绕障 `goto_cell` **100%**、战斗 `goto_cell` **91.7%**、`hold` **91.7%（掉血 0.17）**、中途换目标 **100%**；反事实探针验证 3 格岩石挡子弹 `move_tv` 从 `2.6%` 跃升至 **33.1%**（3 格深坑 `0.8%` 不误判）、贴身火堆 `type=33` `move_tv=30.0% / shoot_tv=18.9%`；M1 `Arbiter` 真机多房闭环 **0 ESCALATE / 157 步** 通过 ABPS 跨进程重放，6 颗种子整层不回血连战 `speedrun` 存活 **83.3%**、Boss 通关 **66.7%**（`bash scripts/run_m3.sh`）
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
