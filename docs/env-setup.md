# 环境准备：在无头 Linux 服务器上准备以撒（Afterbirth+ Linux 版）

AIsaac 要求游戏目录是 **Afterbirth+ v1.06.T1 的 Linux x86-64 版**（Steam build 22878971），
且 `isaac.x64` 的 sha256 必须是：

```
4cf33d83b79338bf4b302a3d8b554d88a96c017c0a7bec0deb625bbaac1f0f15
```

Windows 版（`isaac-ng.exe`）不能用。AIsaac 仓库和镜像都不含游戏资产，必须从自己的 Steam 账号获取。

## 重要：两个运行时前提

1. **持久化目录约定**：当前开发机容器的根分区 `/`（含 `/root`、`/home/ubuntu` 与 `apt` 安装的系统包）为临时 `overlay`，**容器重建后会重置**；只有 `/share` 是持久化共享存储。所有持久资产统一放在 `/share/raoziyang/issac/` 下：

   | 用途 | 持久化路径 |
   |---|---|
   | Python 3.12 虚拟环境（含 `isaacrl-abp==0.2.0`） | `/share/raoziyang/issac/issac-bot/.venv` |
   | 独立版 SteamCMD 及登录缓存 | `/share/raoziyang/issac/tools/{steamcmd,steam_home}` |
   | 桌面版 Steam 安装包与会话备份 | `/share/raoziyang/issac/tools/{debs/steam.deb,ubuntu_steam_backup.tar.gz,ubuntu_steam_offline_config.tar.gz}` |
   | 原始游戏下载目录（只读源） | `/share/raoziyang/issac/isaac-game` |
   | AIsaac 编译工具与游戏副本 | `/share/raoziyang/issac/isaac-abplus/{runtime,tools}` |
   | 运行期本地高速实例目录（`ABP_HOME`） | `/tmp/isaac-abplus`（`instances/` 落本地盘，`runtime/` 与 `tools/` 软链回 `/share`） |

2. **运行时桌面版 Steam 客户端会话（离线模式 + 零云存档影响）**：Steam 版 `isaac.x64` 的 DRM 包装器在**每次新建游戏进程**时都会通过 `SteamAPI_Init()` 检查同一用户下是否运行着**已登录的桌面版 Steam 客户端**（`ubuntu12_32/steam`，详见 [vendor/AIsaac/docs/training.md](../vendor/AIsaac/docs/training.md)）。由于官方桌面版 Steam 禁止以 `root` 运行，项目中统一由系统普通用户 `ubuntu`（`uid=1000`）在无头 `Xvfb (:99)` 上运行桌面版 Steam 与游戏实例。
   - **云存档保护**：除 AIsaac 实例级隔离（独立本地 `XDG_DATA_HOME` + `options.ini` 强制 `SteamCloud=0`、`TryImportSave=0`、`EnableMods=0`）外，首次在线缓存 DRM 凭证后，服务器 Steam 统一以 **离线模式**（`WantsOfflineMode=1`，通过 `ubuntu_steam_offline_config.tar.gz` 覆盖恢复）运行，确保不会同步云存档、不污染成就/时长，也不与个人电脑上的 Steam 冲突。

---

## 步骤 1：下载游戏并构建 runtime（一次性，已完成）

```bash
cd /share/raoziyang/issac/issac-bot
bash scripts/download_isaac.sh <你的Steam账号>
```

（若已从其他 Linux 机器拷入 `/share/raoziyang/issac/isaac-game`，则跳过此步。）

## 步骤 2：启动无头桌面版 Steam 并扫码登录

```bash
cd /share/raoziyang/issac/issac-bot
bash scripts/ensure_env.sh
bash scripts/steam_desktop.sh start
```

然后在本地浏览器打开（VS Code Remote-SSH 会自动转发 `6080` 端口，或使用 `ssh -L 6080:127.0.0.1:6080 <host>`）：

```
http://localhost:6080/vnc.html?autoconnect=true
```

在网页中的 Steam 窗口用手机 Steam App 扫码登录（勾选记住登录）。登录成功后执行一次会话持久化备份，以后容器重启时 `steam_desktop.sh start` 会自动恢复客户端与登录态：

```bash
bash scripts/steam_desktop.sh save
```

## 步骤 3：运行 M0 冒烟验收与吞吐基准

```bash
cd /share/raoziyang/issac/issac-bot
bash scripts/run_m0.sh
```

脚本会以 `ubuntu` 用户在 `DISPLAY=:99` 与本地高速 `ABP_HOME=/tmp/isaac-abplus` 下依次执行：
1. `check_api.py`：离线 720 动作双射与 ABPS 往返校验；
2. `smoke.py`：真机启动、`fork()` 活分叉、ABPS 跨进程恢复、S4 磁盘池、`IsaacBatch` 同步与流式收发验收；
3. `scripts/m0_benchmark.py`：测量冷 `reset`、`fork()`、ABPS 恢复延迟及单实例/多进程并行吞吐，输出 `runs/m0_benchmark.json`。

## M0 实测基准（已完成）

在无头 Linux 容器（Xvfb + Mesa 软件渲染 + 离线模式 Steam + 本地 `/tmp/isaac-abplus`）上，`check_api.py` 与 `smoke.py` 全部通过，`scripts/m0_benchmark.py` 实测结果如下：

- **单实例延迟与吞吐**：
  - 冷 `reset(game_seed=...)`：均值 **57.5 ms**（p50 53.0 ms / p95 73.9 ms）
  - 活进程 `fork()`：均值 **5.69 ms**（p50 5.56 ms / p95 6.53 ms）
  - ABPS 16 步磁带恢复：均值 **74.5 ms**（78 B）
  - 单实例吞吐：**1,239 steps/s** / **4,955 logic frames/s**（**165×** 30fps 实时）
- **`IsaacBatch` 多进程并行吞吐**：
  - 1 worker：2,321 frames/s（77×），parked reuse reset 5.43 ms
  - 2 workers：4,421 frames/s（147×），parked reuse reset 6.15 ms
  - 4 workers：8,358 frames/s（279×），parked reuse reset 7.66 ms
  - 8 workers：**12,187 frames/s**（3,049 steps/s，**406×** 实时），全 8 槽 parked reuse reset **8.12 ms**

## 注意

- 游戏文件只放在 `/share/raoziyang/issac/{isaac-game,isaac-abplus}`，切勿提交进 git 仓库（`.gitignore` 已忽略），也不要分发。
