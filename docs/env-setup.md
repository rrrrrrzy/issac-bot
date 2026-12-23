# 环境准备：在无头 Linux 服务器上准备以撒（Afterbirth+ Linux 版）

AIsaac 要求游戏目录是 **Afterbirth+ v1.06.T1 的 Linux x86-64 版**（Steam build 22878971），
且 `isaac.x64` 的 sha256 必须是：

```
4cf33d83b79338bf4b302a3d8b554d88a96c017c0a7bec0deb625bbaac1f0f15
```

Windows 版（`isaac-ng.exe`）不能用。AIsaac 仓库和它的 Docker 镜像都不含游戏资产，必须从自己的 Steam 账号获取。

## 方案 A（推荐）：SteamCMD 直接在服务器下载

SteamCMD 是 Valve 官方命令行客户端，在 Linux 上运行默认下载 Linux depot。

```bash
# 1) 安装 steamcmd（Ubuntu/Debian 需要 i386 多架构）
sudo dpkg --add-architecture i386
sudo apt update && sudo apt install -y steamcmd
# 或官方压缩包：https://steamcdn-a.akamaihd.net/client/installer/steamcmd_linux.tar.gz

# 2) 用你自己的 Steam 账号登录并下载（会提示 Steam Guard 验证码）
mkdir -p ~/isaac-game
steamcmd +force_install_dir ~/isaac-game \
         +login <你的Steam账号> \
         +app_update 250900 validate \
         +quit
```

- `250900` 是 Rebirth 本体；AB+ 是 DLC（app `570660`）。账号必须同时拥有 Rebirth + Afterbirth + Afterbirth+。
  一般 `app_update 250900` 会带上已拥有的 DLC depot；如果目录里没有 AB+ 内容，再对 `570660` 执行一次 `app_update`。
- 校验：

```bash
ls ~/isaac-game            # 必须直接有 isaac.x64、lib64/、resources/
sha256sum ~/isaac-game/isaac.x64   # 应等于上面的 sha256
```

- 如果 Steam 当前构建已不是 22878971，需要用 [DepotDownloader](https://github.com/steamre/depotdownloader)
  按 manifest 拉旧版：先在 SteamDB 查 build 22878971 对应的 Linux depot manifest ID，再
  `DepotDownloader -app 250900 -depot <depot_id> -manifest <manifest_id> -username <账号>`（同样需要拥有该游戏）。

## 方案 B：从已有 Linux 安装复制

Steam Deck 或装了 Steam 的 Linux 桌面机：

```bash
rsync -a ~/.local/share/Steam/steamapps/common/"The Binding of Isaac Rebirth"/ \
        server:~/isaac-game/
```

## 准备 AIsaac runtime

```bash
export ABP_HOME=~/isaac-abplus
bash sdk/engine/setup_runtime.sh --game-dir ~/isaac-game --home "$ABP_HOME"
```

脚本会：复制游戏到 `$ABP_HOME/runtime`（原目录只读不动）→ 校验 `isaac.x64` 的 sha256 →
给副本 `resources/scripts/main.lua` 追加 `ABP_LUA` 钩子 → 编译 `libabp_turbo.so` 并安装工具。

之后用 AIsaac 0.2.0 的 Docker 镜像只读挂载 `$ABP_HOME/runtime` 到 `/game`，`--network=none` 即可运行冒烟测试。
**运行时不需要 Steam 客户端**，只有下载这一步需要账号登录。

## 注意

- 无头服务器不需要真实显示器：Docker 镜像内含 Xvfb + Mesa 软件渲染。
- 游戏文件只放在服务器/本地，不提交进 git 仓库，也不要分发。
- 开启 Steam Guard 的账号在 steamcmd 中会交互式索要验证码。
