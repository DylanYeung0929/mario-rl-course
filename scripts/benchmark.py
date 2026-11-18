"""Measure environment, preprocessing and optimizer throughput.

This produces the numbers used to set the training budget; no learning is
evaluated here.

Usage:
    PYTHONPATH=src .venv/Scripts/python.exe scripts/benchmark.py --steps 3000 --updates 300
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mario_rl.agent import DQNAgent  # noqa: E402
from mario_rl.config import AgentConfig, Config  # noqa: E402
from mario_rl.envs import make_env  # noqa: E402
from mario_rl.preprocess import preprocess_frame  # noqa: E402
from mario_rl.replay import ReplayBuffer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--updates", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="artifacts/benchmark.json")
    args = ap.parse_args()

    cfg = Config()
    env = make_env(cfg.env.env_id, cfg.env.action_set, render_mode=None)
    rng = np.random.default_rng(0)
    obs, info = env.reset(seed=0)
    decisions = 0
    frames = 0
    t_env = t_pre = 0.0
    t0 = time.perf_counter()
    while decisions < args.steps:
        action = int(rng.integers(env.action_space.n))
        for _ in range(cfg.env.frame_skip):
            obs, reward, te, tr, info = env.step(action)
            frames += 1
            if te or tr:
                break
        t1 = time.perf_counter()
        t_env += t1 - t0
        preprocess_frame(obs, cfg.preprocess.gray_size)
        t_pre += time.perf_counter() - t1
        decisions += 1
        if te or tr:
            obs, info = env.reset(seed=decisions)
        t0 = time.perf_counter()
    wall_env = time.perf_counter() - (t0 - t_env - t_pre)
    env.close()

    av = AgentConfig(device=args.device)
    agent = DQNAgent(env.action_space.n, (4, 84, 84), av)
    replay = ReplayBuffer(1000, (4, 84, 84))
    for _ in range(1000):
        replay.push(
            rng.integers(0, 256, (4, 84, 84), dtype=np.uint8),
            int(rng.integers(env.action_space.n)),
            float(rng.normal()),
            rng.integers(0, 256, (4, 84, 84), dtype=np.uint8),
            False,
            False,
        )
    for _ in range(20):
        agent.update(replay.sample(av.batch_size, rng))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.updates):
        agent.update(replay.sample(av.batch_size, rng))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    update_wall = time.perf_counter() - t0
    per_update_ms = update_wall / args.updates * 1000

    result = {
        "device": str(agent.device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "env_decisions": decisions,
        "env_frames": frames,
        "env_frames_per_s": round(frames / max(t_env + t_pre, 1e-9), 1),
        "agent_decisions_per_s": round(decisions / max(t_env + t_pre, 1e-9), 1),
        "preprocess_ms_per_decision": round(t_pre / decisions * 1000, 3),
        "env_step_ms_per_decision": round(t_env / decisions * 1000, 3),
        "update_ms": round(per_update_ms, 3),
        "updates_per_s": round(args.updates / update_wall, 1),
        "params": agent.online.n_parameters(),
        "replay_memory_mib_50k": round(ReplayBuffer.memory_bytes(50000) / 2**20, 1),
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
