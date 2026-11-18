"""Reference policies: random, NOOP, and a fixed 'right + A' policy.

These are recorded before training so that later progress can be compared
against something other than zero.  A trivial fixed policy is not learning.

Usage:
    PYTHONPATH=src .venv/Scripts/python.exe scripts/baselines.py --episodes 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mario_rl.config import Config  # noqa: E402
from mario_rl.envs import make_env  # noqa: E402
from mario_rl.evaluate import run_episode, summarize  # noqa: E402


class FixedPolicy:
    def __init__(self, action: int | None, n_actions: int):
        self.action = action
        self.n_actions = n_actions

    def select_action(self, obs, epsilon, rng):
        if self.action is None:
            return int(rng.integers(self.n_actions))
        return int(self.action)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--max-decisions", type=int, default=1000)
    args = ap.parse_args()

    out = ROOT / "artifacts" / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    cfg.env.max_episode_decisions = args.max_decisions
    env = make_env(cfg.env.env_id, cfg.env.action_set, render_mode="rgb_array")
    meanings = env.get_action_meanings()
    policies = {
        "random": FixedPolicy(None, env.action_space.n),
        "noop": FixedPolicy(0, env.action_space.n),
        "right_a": FixedPolicy(2, env.action_space.n),  # SIMPLE_MOVEMENT[2] = right + A
    }
    all_records = {}
    for name, policy in policies.items():
        recs = []
        for i in range(args.episodes):
            video = out / f"{name}_ep{i:02d}.mp4" if i == 0 else None
            rec = run_episode(
                env,
                policy,
                cfg,
                seed=i,
                epsilon=1.0 if name == "random" else 0.0,
                rng=np.random.default_rng(i),
                record_path=video,
            )
            rec["policy"] = name
            recs.append(rec)
        all_records[name] = {"episodes": recs, "summary": summarize(recs)}
        print(name, json.dumps(all_records[name]["summary"], ensure_ascii=False))
    env.close()
    with open(out / "baselines.json", "w", encoding="utf-8") as fh:
        json.dump({"action_meanings": meanings, "results": all_records}, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
