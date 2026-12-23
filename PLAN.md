# 以撒 AI 项目计划：可干预战斗 RL + LLM 宏观层

## 0. 已定决策

| 项 | 决定 |
|---|---|
| 游戏版本 | 先用 **Afterbirth+ v1.06.T1**（Linux x86-64，Steam build 22878971），后期再迁移 Repentance+ |
| 宏观层 | 先做 **LLM agent**（低频意图，不直接出逐帧动作） |
| 运行/训练环境 | 无头 Linux 服务器（Xvfb + Mesa 软件渲染；Docker） |
| 战斗层 v1 范围 | 只学 **move × shoot**；炸弹/主动道具/药丸/丢弃头由仲裁层持有并掩码为 0，后续再加 |
| 环境基座 | **AIsaac SDK 0.2.0**（`isaacrl-abp`）作为唯一环境接口；训练器参考 0.1.0 的 `GpuMaskablePPO` 自行移植 |

## 1. 为什么是 0.2.0 而不是 0.1.0

| 维度 | 0.1.0 `abplus_gym`（仓库根） | 0.2.0 `isaacrl-abp`（`sdk/`） |
|---|---|---|
| 定位 | 旧版完整训练工作台 | 新 SDK：干净的环境 + 评测接口 |
| 动作 | `Discrete(180)` = move9×shoot5×bomb2×item2 | `Discrete(720)` = 再加 pill2×drop2 |
| 观测 | 256 可见实体 + 7×9×15 地形 + 64 帧历史 | `visible-v3` 二进制行格式（131072 B 缓冲）：`canvas[16,28,5]`、**`minimap[169]`**、`P[192]`、`local[9,9,5]`、`E[64]`、**`N` 背包、`S` 槽位** |
| 决策步长 | 2 逻辑帧/步 | 4 逻辑帧/步 |
| 训练器 | 自带 `GpuMaskablePPO` + GPU rollout buffer + Transformer/GeometryPolicy + PLR + 课程房间目录 + 奖励档 + evaluate/replay/dashboard | **不带 PPO**；但带 `transformer_obs.py` / `tok_obs.py`（观测→token 编码器） |
| 重置/并行 | 双实例 standby 切换 | 活进程 `fork()` 分叉 + `park/reuse` 锚点 + `IsaacBatch` 同步/流式 |
| 快照/复现 | 无 | ABPS v1 动作磁带（含**干预事件**）+ S4 SQLite `StatePool`/`Scheduler`，见证值校验 |
| 评测 | 自定 seeds + HTML 回放 | `IsaacBench v1`：同锚点 agent vs patrol 配对、置信区间、`--verify` 重放核对 |
| 部署 | 本机 + 已登录 Steam + X | 仅 CPU 的 Docker 镜像，离线自检 + 真机 smoke，`--network=none` 只读挂载 runtime |

**选 0.2.0 的理由**：① `visible-v3` 原生带小地图和背包，正是 LLM 宏观层要的；② `fork()` + ABPS 磁带（含干预事件）是"干预/回放/复盘"的地基；③ 720 动作因子化，天然支持按头仲裁（战斗给 move/shoot，宏观给其余头）。0.1.0 仅作为训练代码参考（PPO、课程、奖励设计、回放页）。

## 2. 架构

```
L2 宏观层（LLM agent）
   房间边界/清房后/升级请求时被调用
   输入：可见小地图、当前房间、玩家属性、背包/槽位、资源、已访问记录
   输出：intent JSON（goal / mask / 交给 executor 的宏观原语）
        │
L0 仲裁层 Arbiter（确定性、逐帧）
   状态机：MACRO / COMBAT / TAKEOVER / ESCALATE
   合成动作：action_code(move, shoot, bomb=0, item=0, pill=0, drop=0)
   动作掩码、超时升级、事件日志（写入 ABPS 磁带）
        │
L1 战斗策略（RL policy）
   输入：visible-v3 公开观测 + goal 向量 + 上一动作 + 64 帧历史
   输出：move(9) × shoot(5) = 45 种
```

### 2.1 干预协议（草案）

```json
{"type":"goal",    "kind":"clear|goto_cell|goto_door|hold", "target":[x,y], "timeout_frames":180}
{"type":"mask",    "bomb":false, "item":false, "pill":false, "drop":false}
{"type":"takeover","source":"llm|human", "until":"release|frame:N"}
{"type":"cancel",  "id":"..."}
```

- **默认交接**：进房有敌人 → COMBAT；清房 → 交还 MACRO。
- **战斗中干预**：LLM 改 goal / 加掩码；超时或卡死（N 秒无进展）→ ESCALATE 通知宏观层。
- **硬抢占**：保留接口，无头服务器上主要给远程客户端/未来人类玩家用。
- 所有干预写成事件，随 ABPS 磁带可确定性回放。

### 2.2 战斗策略

- 观测：`visible-v3`（只用公开可见字段，不喂 `info`/种子/内部 HP）+ goal 向量（kind one-hot + 目标相对坐标/距离）+ 上一动作。
- 网络：参考 0.1.0 `GeometryPolicy`——4 层 causal Transformer（64 帧）+ 因子化头（move 9 / shoot 5）+ 几何辅助头；起步可先用更小网络验证管线。
- 奖励（v1，无炸弹项）：清房 + 敌人 HP 下降进度 − 受伤惩罚 − 时间/空放惩罚 − 死亡；goal 激活时加目标点势能 shaping。逐项消融防 reward hacking。
- 课程：单怪无敌 → 单怪正常 → 多怪 → 弹幕场 → Boss（Monstro/Horf）→ 随机房间池 → 随机 build 参数（domain randomization）→ 随机目标点（clear 70% / 随机格 20% / 门 10%）。
- 评测指标：清房胜率、平均掉血、清房时间、Boss 胜率、未见房间/敌人泛化、随机 build 鲁棒性、目标达成率。

### 2.3 LLM 宏观层

- **调用时机**：房间边界、清房后、战斗卡死升级时；战斗中只做异步 goal 调整，不阻塞逐帧循环。
- **状态包**（全部来自可见观测，不泄漏种子/内部状态）：`minimap[169]`、当前房间类型/形状/门（slot、open、locked、target_type）、玩家属性与血量、背包 `N` / 槽位 `S`、金币/炸弹/钥匙、已访问房间记录。
- **输出**：受限 JSON schema；executor 校验后执行。
- **宏观原语**：`goto_door(slot)`、`goto_cell + bomb`、`pickup/use`、`wait`、`clear`（交给战斗）。由确定性 executor 执行（短距离导航/交互用脚本或 `exec`/`lua`），期间遇敌交还 COMBAT。
- **容错**：LLM 超时/输出非法 → 默认动作（继续清房或走已探索房间）；每一步意图都记日志。
- **记忆**：局内事件摘要（每房间：结果、掉血、获得的道具），作为下一轮上下文。

### 2.4 无头 Linux 部署

- 环境侧：AIsaac 0.2.0 Docker 镜像（CPU-only，Xvfb + Mesa）跑游戏实例；`setup_runtime.sh` 一次性准备 runtime 副本（需要一次已登录的 Steam 会话），之后 `--network=none` 只读挂载。
- 训练侧：单独 GPU 进程（PPO learner + 多 worker），不与游戏实例混进程。
- M0 先实测吞吐（单实例帧/秒、并行实例数、reset/fork 延迟）。

## 3. 拟建目录结构

```
issac/
  PLAN.md
  vendor/AIsaac/            # 上游（建议固定 commit，必要时以 patch 维护）
  src/arbiter/              # 状态机、干预协议、动作合成、事件日志
  src/combat/               # env wrapper、obs/goal 编码、PPO、奖励、课程、评测
  src/macro/                # LLM agent、状态包、intent schema、executor
  configs/
  scripts/
  tests/
```

## 4. 里程碑

| 阶段 | 内容 | 验收标准 |
|---|---|---|
| M0 环境验证（1–2 天） | 服务器跑 0.2.0 Docker 离线自检 + 真机 smoke；实测吞吐与 fork/reset 延迟 | 冒烟全过；有吞吐/延迟基准数字 |
| M1 仲裁层契约（3–5 天） | Arbiter + 干预协议 + 事件日志；脚本化 macro + 巡逻 combat 跑通"清房→交还→走到门→进下一房" | 闭环 demo；事件可回放 |
| M2 战斗基线（1–2 周） | 移植/编写 PPO（move×shoot 45 动作），单怪/少怪课程 | 在选定课程上稳定清房，评测报告可复现 |
| M3 目标条件化（1–2 周） | 加 goal 输入与目标点 shaping，训练 clear / goto_cell / goto_door | 中途改 goal 时策略按预期转向；目标达成率达标 |
| M4 干预系统（~1 周） | 掩码、超时升级、硬抢占接口、干预事件回放 | 端到端干预 demo |
| M5 LLM 宏观层接入（1–2 周） | 状态包、intent schema、executor、LLM agent 闭环 | LLM 能在清房后自主选门/炸隐藏房并指挥战斗层 |
| M6 泛化与整层评测（持续） | 随机 build、更多房间/Boss、整层指标 | 端到端 AI 试玩报告 |

## 5. 风险与注意

- **版本锁死**：0.2.0 原生层只认 AB+ 1.06.T1 Linux。迁移 Rep+ 时：仲裁层/意图 schema/宏观层保持版本无关，环境桥与战斗策略重做（参考社区 Repentance 仓库）。
- **0.2.0 没有现成 PPO**：训练器需移植 0.1.0 的 `GpuMaskablePPO` 或自写；`transformer_obs.py`/`tok_obs.py` 可复用。
- **决策步长 4 帧（~133 ms）** 比 0.1.0 的 2 帧（~67 ms）粗，对躲弹幕有影响，M0/M2 需实测是否可接受。
- **build 泛化**：v1 只覆盖普通眼泪类攻击；硫磺火、妈刀、蓄力类等特殊攻击后续再做。
- **LLM 延迟/幻觉**：schema 校验 + executor 安全边界 + 默认策略兜底。
- **许可证**：AIsaac 为 GPL-3.0，内部使用无妨，分发衍生作品需注意。
- **游戏资产**：需自有正版 AB+ 副本，仓库不含任何游戏资产。
