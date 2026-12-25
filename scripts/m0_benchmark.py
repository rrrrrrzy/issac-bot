"""M0 环境吞吐与延迟基准测试（基于 AIsaac SDK 0.2.0 / IsaacRL/ABP-v0）。

测量指标（对应 PLAN.md M0 验收标准）：
1. 单实例冷启动 reset(game_seed=...) 延迟（mean / p50 / p95 ms）
2. 单实例活进程 fork() 延迟（mean / p50 / p95 ms）
3. ABPS 磁带 save_state() + reset(state=...) 恢复延迟（mean / p50 / p95 ms）
4. 单实例逐决策步吞吐（steps/s、logic frames/s、相对 30 fps 实时倍速 x）
5. IsaacBatch 多实例并行吞吐（不同 worker 数下的总 logic frames/s、实时倍速 x、park/reuse 重置延迟）
"""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import time
from typing import Dict, List

import gymnasium as gym
import numpy as np

from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.isaac_gym import ENV_ID, decode
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import action_code


def _summary_ms(samples_s: List[float]) -> Dict[str, float]:
    arr = np.asarray(samples_s, dtype=np.float64) * 1000.0
    return {
        "n": int(arr.size),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
    }


def bench_single(port: int, n_resets: int, n_forks: int, n_steps: int) -> Dict[str, object]:
    reset_times: List[float] = []
    fork_times: List[float] = []
    state_replay_times: List[float] = []

    with closing(launch("m0solo", port)) as root, gym.make(
        ENV_ID, instance=root, task="floor", horizon=max(n_steps + 64, 512)
    ) as env:
        # 预热一次
        obs, _ = env.reset(options={"game_seed": 57})
        _ = decode(obs)

        # 1) 冷 reset(game_seed=...) 延迟
        for i in range(n_resets):
            t0 = time.perf_counter()
            obs, _ = env.reset(options={"game_seed": 100 + i})
            reset_times.append(time.perf_counter() - t0)
            assert obs["length"] > 0

        # 推进几步后测 fork() 与 ABPS state 恢复
        patrol_actions = [
            action_code(3, 1, 0, 0, 0, 0),
            action_code(5, 2, 0, 0, 0, 0),
            action_code(7, 3, 0, 0, 0, 0),
            action_code(1, 4, 0, 0, 0, 0),
        ]
        for k in range(16):
            obs, _, term, trunc, _ = env.step(patrol_actions[k % 4])
            if term or trunc:
                obs, _ = env.reset(options={"game_seed": 200 + k})

        # 2) 活分叉 fork() 延迟
        for _ in range(n_forks):
            t0 = time.perf_counter()
            child, child_obs, _ = env.unwrapped.fork()
            fork_times.append(time.perf_counter() - t0)
            assert child_obs["length"] > 0
            child.close()

        # 3) ABPS 磁带保存 + 同进程恢复延迟（16 步前缀）
        saved_bytes = env.unwrapped.save_state()
        for _ in range(n_resets):
            t0 = time.perf_counter()
            restored_obs, _ = env.reset(options={"state": saved_bytes})
            state_replay_times.append(time.perf_counter() - t0)
            assert restored_obs["length"] > 0

        # 4) 单实例连续 step 吞吐
        env.reset(options={"game_seed": 57})
        total_steps = 0
        total_logic_frames = 0
        prev_frames = 0
        t_start = time.perf_counter()
        while total_steps < n_steps:
            act = patrol_actions[total_steps % 4]
            obs, _, term, trunc, info = env.step(act)
            total_steps += 1
            cur_frames = int(info["frames"])
            delta_frames = cur_frames - prev_frames
            if delta_frames > 0:
                total_logic_frames += delta_frames
            prev_frames = cur_frames
            if term or trunc:
                env.reset(options={"game_seed": 57 + total_steps})
                prev_frames = 0
        elapsed = time.perf_counter() - t_start

    steps_per_sec = total_steps / elapsed
    frames_per_sec = total_logic_frames / elapsed
    return {
        "cold_reset": _summary_ms(reset_times),
        "live_fork": _summary_ms(fork_times),
        "abps_replay_16steps": _summary_ms(state_replay_times),
        "abps_bytes_16steps": len(saved_bytes),
        "throughput": {
            "steps": total_steps,
            "logic_frames": total_logic_frames,
            "wall_seconds": round(elapsed, 4),
            "steps_per_sec": round(steps_per_sec, 2),
            "logic_frames_per_sec": round(frames_per_sec, 2),
            "realtime_speedup_x": round(frames_per_sec / 30.0, 2),
        },
    }


def bench_batch(workers_list: List[int], base_port: int, steps_per_worker: int) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for idx, n_workers in enumerate(workers_list):
        port = base_port + idx * 32
        starts = [{"game_seed": 1000 + i, "park": True} for i in range(n_workers)]
        horizon = max(steps_per_worker + 64, 512)
        with IsaacBatch(
            n_workers, port=port, task="floor", horizon=horizon, profile=None, copy=False
        ) as vec:
            t_boot0 = time.perf_counter()
            vec.reset(options={"starts": starts})
            boot_s = time.perf_counter() - t_boot0

            # 测全槽 parked anchor reuse reset 延迟
            reuse_times: List[float] = []
            all_mask = np.ones(n_workers, dtype=bool)
            for _ in range(5):
                t0 = time.perf_counter()
                vec.reset(options={"reset_mask": all_mask, "reuse": True})
                reuse_times.append(time.perf_counter() - t0)

            # 测同步批量 step 吞吐
            patrol = np.array(
                [action_code((i % 4) * 2 + 1, (i % 4) + 1, 0, 0, 0, 0) for i in range(n_workers)],
                dtype=np.int64,
            )
            prev_frames = np.zeros(n_workers, dtype=np.int64)
            total_frames = 0
            t_step0 = time.perf_counter()
            for _ in range(steps_per_worker):
                _, _, term, trunc, info = vec.step(patrol)
                cur_frames = np.asarray(info["frames"], dtype=np.int64)
                delta = np.maximum(cur_frames - prev_frames, 0)
                total_frames += int(delta.sum())
                prev_frames = cur_frames
                done = term | trunc
                if done.any():
                    vec.reset(options={"reset_mask": done, "reuse": True})
                    prev_frames[done] = 0
            elapsed = time.perf_counter() - t_step0

        total_steps = steps_per_worker * n_workers
        fps = total_frames / elapsed
        results.append(
            {
                "workers": n_workers,
                "initial_boot_and_park_s": round(boot_s, 3),
                "parked_reuse_reset_all_slots": _summary_ms(reuse_times),
                "steps_per_worker": steps_per_worker,
                "total_env_steps": total_steps,
                "total_logic_frames": total_frames,
                "wall_seconds": round(elapsed, 4),
                "env_steps_per_sec": round(total_steps / elapsed, 2),
                "logic_frames_per_sec": round(fps, 2),
                "realtime_speedup_x": round(fps / 30.0, 2),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="M0 AIsaac 0.2.0 吞吐与延迟基准测试")
    parser.add_argument("--port", type=int, default=28300, help="起始本地桥接端口")
    parser.add_argument("--resets", type=int, default=10, help="单实例 reset 采样次数")
    parser.add_argument("--forks", type=int, default=20, help="单实例活分叉 fork 采样次数")
    parser.add_argument("--single-steps", type=int, default=500, help="单实例连续决策步数")
    parser.add_argument("--batch-steps", type=int, default=250, help="并行测试每槽决策步数")
    parser.add_argument(
        "--workers",
        type=str,
        default="1,2,4,8",
        help="逗号分隔的 IsaacBatch 并行槽数列表，例如 1,2,4,8",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="runs/m0_benchmark.json",
        help="输出基准报告 JSON 路径",
    )
    args = parser.parse_args()

    workers_list = [int(x) for x in args.workers.split(",") if x.strip()]
    print(f"[m0_benchmark] ABP_HOME={os.environ.get('ABP_HOME', '~/isaac-abplus')}")
    print(f"[m0_benchmark] 1/2 测试单实例延迟与吞吐 (steps={args.single_steps})...")
    single_res = bench_single(args.port, args.resets, args.forks, args.single_steps)
    print(json.dumps(single_res, indent=2, ensure_ascii=False))

    print(f"[m0_benchmark] 2/2 测试 IsaacBatch 多进程并行吞吐 (workers={workers_list})...")
    batch_res = bench_batch(workers_list, args.port + 100, args.batch_steps)
    print(json.dumps(batch_res, indent=2, ensure_ascii=False))

    report = {
        "sdk": "isaacrl-abp==0.2.0",
        "env_id": ENV_ID,
        "cpu_count": os.cpu_count(),
        "single": single_res,
        "batch": batch_res,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[m0_benchmark] 基准测试完成，报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
