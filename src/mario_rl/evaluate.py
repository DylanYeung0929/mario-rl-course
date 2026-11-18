"""Deterministic evaluation rollouts, metrics and video export.

Evaluation never updates parameters and never touches the replay buffer.  The
policy is greedy by default; the exact epsilon, seeds and action-choice mode
are written into every evaluation record.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from .preprocess import FrameStack, preprocess_frame

REWARD_COMPONENTS = ("progress", "time", "score", "coins", "powerup", "completion", "death")


def _new_episode_record() -> dict[str, Any]:
    return {
        "raw_return": 0.0,
        "raw_return_unclipped_env": 0.0,
        "components": {k: 0.0 for k in REWARD_COMPONENTS},
        "max_x_pos": 0,
        "env_frames": 0,
        "decisions": 0,
        "actions": [],
        "act_time_s": 0.0,
    }


def run_episode(
    env,
    agent,
    cfg,
    *,
    seed: int | None = None,
    epsilon: float | None = None,
    rng: np.random.Generator | None = None,
    record_path: str | Path | None = None,
    record_every: int = 1,
) -> dict[str, Any]:
    """Run one evaluation episode and return a JSON-serialisable record."""
    eps = cfg.agent.eval_epsilon if epsilon is None else float(epsilon)
    rng = rng or np.random.default_rng(0)
    stack = FrameStack(cfg.preprocess.stack, cfg.preprocess.gray_size)

    raw, info = env.reset(seed=seed)
    stack.reset(preprocess_frame(raw, cfg.preprocess.gray_size))
    rec = _new_episode_record()
    rec["seed"] = seed
    rec["epsilon"] = eps
    rec["max_x_pos"] = int(info.get("x_pos_max", info.get("x_pos", 0)))

    writer = None
    if record_path is not None:
        Path(record_path).parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            str(record_path), fps=60, codec="libx264", quality=7, macro_block_size=None
        )

    try:
        for decision in range(cfg.env.max_episode_decisions):
            t0 = time.perf_counter()
            action = agent.select_action(stack.get(), eps, rng)
            rec["act_time_s"] += time.perf_counter() - t0
            rec["actions"].append(int(action))

            terminated = truncated = False
            for k in range(cfg.env.frame_skip):
                raw, reward, terminated, truncated, info = env.step(action)
                rec["raw_return"] += float(reward)
                # Unclipped environment internal sum (env clamps each frame to
                # [-15, 15]; the project itself neither clips nor shapes).
                rec["raw_return_unclipped_env"] += float(
                    info.get("reward_total_unclipped", reward)
                )
                rec["env_frames"] += 1
                for key in REWARD_COMPONENTS:
                    rec["components"][key] += float(info["reward_components"].get(key, 0.0))
                rec["max_x_pos"] = max(
                    rec["max_x_pos"],
                    int(info.get("x_pos_max", 0)),
                    int(info.get("x_pos", 0)),
                )
                if writer is not None and (rec["env_frames"] - 1) % record_every == 0:
                    writer.append_data(raw)
                if terminated or truncated:
                    break

            stack.push(preprocess_frame(raw, cfg.preprocess.gray_size))
            rec["decisions"] += 1
            if terminated or truncated:
                break
    finally:
        if writer is not None:
            writer.close()

    # Reaching the decision limit is an artificial time-limit truncation, not a
    # natural episode end.  Mark it explicitly so failure statistics are honest.
    if not (terminated or truncated) and rec["decisions"] >= cfg.env.max_episode_decisions:
        truncated = True

    rec["terminated"] = bool(terminated)
    rec["truncated"] = bool(truncated)
    rec["clear"] = bool(info.get("flag_get", False))
    rec["death"] = bool(info.get("is_dead", False) or info.get("is_dying", False))
    if rec["clear"]:
        reason = "clear"
    elif rec["death"] or (terminated and not rec["clear"]):
        reason = "death"
    elif truncated:
        reason = "timeout"
    else:
        reason = "incomplete"
    rec["failure_reason"] = reason
    rec["episode_length_decisions"] = rec["decisions"]
    rec["episode_length_frames"] = rec["env_frames"]
    rec["video"] = str(record_path) if record_path is not None else None

    acts = np.asarray(rec["actions"], dtype=np.int64)
    if len(acts):
        counts = np.bincount(acts, minlength=env.action_space.n).astype(int).tolist()
        rec["action_counts"] = counts
        rec["action_distribution"] = (np.asarray(counts) / len(acts)).round(4).tolist()
        rec["inference_decisions_per_s"] = round(rec["decisions"] / max(rec["act_time_s"], 1e-9), 1)
    else:
        rec["action_counts"] = []
        rec["action_distribution"] = []
        rec["inference_decisions_per_s"] = 0.0
    rec.pop("actions")
    return rec


def evaluate(
    env,
    agent,
    cfg,
    *,
    episodes: int,
    seeds: list[int] | None = None,
    epsilon: float | None = None,
    record_dir: str | Path | None = None,
    tag: str = "eval",
) -> list[dict[str, Any]]:
    """Run several evaluation episodes on an already-created env."""
    seeds = seeds or list(range(episodes))
    records = []
    for i in range(episodes):
        seed = int(seeds[i % len(seeds)])
        video = None
        if record_dir is not None:
            video = Path(record_dir) / f"{tag}_ep{i:02d}_seed{seed}.mp4"
        rec = run_episode(
            env, agent, cfg, seed=seed, epsilon=epsilon, record_path=video
        )
        rec["eval_episode"] = i
        records.append(rec)
    return records


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate evaluation records (mean/std/min/max over episodes)."""
    if not records:
        return {}
    keys = ["raw_return", "max_x_pos", "episode_length_decisions", "episode_length_frames"]
    out: dict[str, Any] = {
        "n": len(records),
        "clear_rate": float(np.mean([r["clear"] for r in records])),
        "death_rate": float(np.mean([r["failure_reason"] == "death" for r in records])),
        "timeout_rate": float(np.mean([r["failure_reason"] == "timeout" for r in records])),
        "failures": {r["failure_reason"]: sum(1 for x in records if x["failure_reason"] == r["failure_reason"]) for r in records},
    }
    for k in keys:
        vals = np.asarray([r[k] for r in records], dtype=float)
        out[k] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
    return out
