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
  - **M3 目标条件化**：`src/combat/goals.py`、`src/combat/room_catalog.py`、`src/combat/ppo_m3.py`、`src/combat/eval_m3.py` 实现全房 `16×28` 视野 `canvas_cnn`、完整敌人分型与前摇编码（`type / variant / kind / anim_id / champion / height / fall / sprite_frame / flip_x`）、1,022 真实 AB+ 房型目录（普通 1×1、2×1/1×2/2×2 大房、全部 13 种 Basement Boss 与 7 大罪/Super/Krampus Miniboss）+ `GotoRoomSlot` 在线加载、`clear / goto_cell / hold` 目标引擎与 BFS 测地势能 shaping、以及 `steady` 稳健 / `speedrun` 速通单模型双风格条件化；48 路并行（~950 env_sps）从头训练 200 万步后，在 205 个未见真实房型上验证：`goto_cell` 达 **83.3%（战斗）/ 87.5%（大房障碍）**、`hold` 达 **83.3%（掉血仅 0.12）**、中途改 goal 转向到达率 **95.8%**，同一批未见普通 1×1 房上 `steady`（清房 66.7% / 无伤 41.7% / 掉血 0.88 / 86.4 步）与 `speedrun`（清房速度提速 **30%** 至 60.8 步）出现清晰风格分化，反事实测试验证策略能响应敌人变体与 Monstro 滞空前摇（`shoot_tv=10.5%`），并 0 升级跑通 M1 `Arbiter` 真机多房干预闭环与跨进程 ABPS 回放校验（`bash scripts/run_m3.sh`）
- 下一步：**M4 干预系统**（掩码动态切换、超时升级链路、远程/人类硬抢占接口、完整干预事件回放 Demo）或直接推进 **M5 LLM 宏观层接入**。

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
