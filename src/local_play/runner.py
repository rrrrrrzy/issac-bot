"""Interactive real-time runner loop for local macOS Afterbirth+ play."""
from __future__ import annotations

from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Any

from arbiter import CombatStyle, GoalIntent, GoalKind
from arbiter.stubs import HeuristicCombatPolicy

from .controller import ControlMode, LocalPlayController
from .ipc import DEFAULT_IPC_DIR, FileBridge
from .safety import check_local_safety, format_safety_report


def resolve_device(requested: str = "auto") -> str:
    """Choose inference device. For batch=1 recurrent combat, CPU is typically lowest latency on macOS."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def _spawn_stdin_reader(cmd_q: "queue.Queue[str]", stop_ev: threading.Event) -> threading.Thread | None:
    if not sys.stdin or not sys.stdin.isatty():
        return None

    def _worker() -> None:
        while not stop_ev.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                break
            cmd_q.put(line.strip())

    t = threading.Thread(target=_worker, name="local-play-stdin", daemon=True)
    t.start()
    return t


def _handle_terminal_command(cmd_line: str, controller: LocalPlayController) -> bool:
    """Process one interactive terminal command. Returns False if user requested quit."""
    if not cmd_line:
        return True
    parts = cmd_line.strip().split()
    cmd = parts[0].lower()

    if cmd in ("q", "quit", "exit"):
        return False
    if cmd in ("auto", "combat", "manual"):
        controller.set_mode(ControlMode(cmd))
        print(f"[local_play] 模式已切换 -> {controller.mode.value}", flush=True)
    elif cmd in ("steady", "speedrun"):
        controller.set_style(CombatStyle(cmd))
        print(f"[local_play] 战斗风格已切换 -> {controller.style.value}", flush=True)
    elif cmd == "clear":
        controller.set_goal(GoalIntent(kind=GoalKind.CLEAR, target=None, timeout_frames=None, style=controller.style))
        print("[local_play] 已下发目标 -> clear", flush=True)
    elif cmd == "hold":
        controller.set_goal(GoalIntent(kind=GoalKind.HOLD, target=None, timeout_frames=180, style=controller.style))
        print("[local_play] 已下发目标 -> hold (180 frames)", flush=True)
    elif cmd == "goto" and len(parts) == 3:
        try:
            c, r = int(parts[1]), int(parts[2])
            controller.set_goal(
                GoalIntent(kind=GoalKind.GOTO_CELL, target=(c, r), timeout_frames=240, style=controller.style)
            )
            print(f"[local_play] 已下发目标 -> goto_cell ({c}, {r})", flush=True)
        except ValueError as exc:
            print(f"[local_play] goto 参数无效: {exc}", flush=True)
    elif cmd == "cancel":
        controller.set_goal(None)
        print("[local_play] 已取消自定义目标", flush=True)
    elif cmd == "det":
        controller.set_deterministic(True)
        print("[local_play] 推理采样 -> deterministic (贪心)", flush=True)
    elif cmd == "stoch":
        controller.set_deterministic(False)
        print("[local_play] 推理采样 -> stochastic (随机采样)", flush=True)
    elif cmd == "status":
        s = controller.stats
        print(
            f"[local_play] mode={controller.mode.value} style={controller.style.value} "
            f"state={s.last_mode_tag} steps={s.steps} ai_steps={s.ai_active_steps} "
            f"rooms={len(s.rooms_visited)} cleared={len(s.rooms_cleared)} infer={s.infer_ms_ema:.2f}ms",
            flush=True,
        )
    elif cmd in ("h", "help"):
        print(
            "[local_play] 终端指令: auto | combat | manual | steady | speedrun | "
            "clear | goto <col> <row> | hold | cancel | det | stoch | status | quit",
            flush=True,
        )
    else:
        print(f"[local_play] 未知指令: {cmd_line!r}（输入 help 查看可用指令）", flush=True)
    return True


def run_local_session(
    *,
    ckpt_path: str | Path | None,
    policy_kind: str = "rl",
    mode: ControlMode = ControlMode.AUTO,
    style: CombatStyle = CombatStyle.STEADY,
    deterministic: bool = True,
    device: str = "auto",
    ipc_dir: str | Path = DEFAULT_IPC_DIR,
    allow_online_steam: bool = False,
    skip_safety_check: bool = False,
    log_events_path: str | Path | None = None,
    poll_interval_s: float = 0.0005,
) -> int:
    """Run the real-time local inference bridge until interrupted."""
    if not skip_safety_check:
        report = check_local_safety(require_mod=True)
        print(format_safety_report(report), flush=True)
        if not report.ready_to_play and not allow_online_steam:
            return 2

    if policy_kind == "heuristic":
        combat_policy: Any = HeuristicCombatPolicy()
        policy_desc = "HeuristicCombatPolicy (离线规则基线，无需模型权重)"
    else:
        if not ckpt_path:
            print("[local_play] 错误：请通过 --ckpt 指定训练好的模型路径（例如 runs/m3_ppo_v3/best.pt）。", flush=True)
            return 2
        ckpt = Path(ckpt_path)
        if not ckpt.is_file():
            print(f"[local_play] 错误：找不到模型文件: {ckpt}", flush=True)
            return 2
        eff_device = resolve_device(device)
        from combat.policy_adapter import RLCombatPolicy

        combat_policy = RLCombatPolicy.from_checkpoint(ckpt, device=eff_device, deterministic=deterministic)
        combat_policy.default_style = style
        policy_desc = f"RLCombatPolicy ({ckpt.name}, device={eff_device}, det={deterministic})"

    controller = LocalPlayController(
        combat_policy,
        mode=mode,
        style=style,
        record_events=log_events_path is not None,
    )
    bridge = FileBridge(ipc_dir=ipc_dir)
    bridge.write_inactive(status="READY")

    stop_ev = threading.Event()

    def _on_signal(_sig: int, _frame: Any) -> None:
        stop_ev.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    cmd_q: queue.Queue[str] = queue.Queue()
    _spawn_stdin_reader(cmd_q, stop_ev)

    print("", flush=True)
    print(f"[local_play] 策略加载成功 : {policy_desc}", flush=True)
    print(f"[local_play] 初始模式/风格: mode={mode.value} | style={style.value}", flush=True)
    print(f"[local_play] IPC 桥接目录 : {bridge.ipc_dir}", flush=True)
    print("[local_play] 游戏内热键   : F6 切换模式(AUTO/COMBAT/MANUAL) | F7 切换风格(STEADY/SPEEDRUN) | F8 紧急手动接管", flush=True)
    print("[local_play] 终端指令     : 输入 auto / combat / manual / steady / speedrun / status / help / quit", flush=True)
    print("[local_play] 等待游戏连接...（请用 Steam 以 `--luadebug` 启动以撒并进入一局游戏）", flush=True)

    connected = False
    last_rx_time = 0.0
    last_seq = 0
    last_game_frame = 0
    last_printed_status = ""

    try:
        while not stop_ev.is_set():
            # Drain terminal commands
            while True:
                try:
                    line = cmd_q.get_nowait()
                except queue.Empty:
                    break
                if not _handle_terminal_command(line, controller):
                    stop_ev.set()
                    break
            if stop_ev.is_set():
                break

            raw = bridge.read_state()
            if raw is None:
                if connected and (time.monotonic() - last_rx_time) > 3.0:
                    connected = False
                    print("[local_play] 超过 3 秒未收到游戏帧，等待重新连接...", flush=True)
                time.sleep(poll_interval_s if connected else 0.02)
                continue

            if not connected:
                connected = True
                print(
                    f"[local_play] 已连接到本地以撒！(frame={raw.get('frame', 0)}, stage={raw.get('stage', '?')})",
                    flush=True,
                )
            last_rx_time = time.monotonic()

            payload, notices = controller.process_raw_state(raw)
            bridge.write_action(payload)
            last_seq = int(payload["seq"])
            last_game_frame = int(payload["game_frame"])

            for note in notices:
                print(f"[local_play] {note}", flush=True)

            cur_status = str(payload["status"])
            if cur_status != last_printed_status:
                print(
                    f"[local_play] [{cur_status}] move={payload['move']} shoot={payload['shoot']} "
                    f"infer={payload['infer_ms']:.2f}ms",
                    flush=True,
                )
                last_printed_status = cur_status
    finally:
        bridge.write_inactive(seq=last_seq, game_frame=last_game_frame, status="STOPPED")
        if log_events_path is not None and controller.event_log is not None:
            saved = controller.event_log.save_jsonl(log_events_path)
            print(f"[local_play] 已保存事件日志 -> {saved} ({len(controller.event_log.records)} steps)", flush=True)
        print("[local_play] 已安全释放全部游戏控制权并退出。", flush=True)

    return 0
