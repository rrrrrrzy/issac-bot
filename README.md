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
- 下一步：**M2 战斗基线**（`src/combat/` 观测/动作封装、PPO 训练器与单怪/少怪课程）。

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
