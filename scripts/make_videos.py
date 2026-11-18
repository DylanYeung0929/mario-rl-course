"""Record the required evaluation videos from frozen checkpoints.

Pre-defined selection rule (decided before the formal results are inspected):

* Stage videos (early/mid/late) use **seed 0 of each algorithm**:
  100k, 500k, 1M checkpoints, greedy policy.
* One final 1M greedy episode is recorded for **all six runs**; this gives the
  best/worst sample without cherry-picking the best seed only.
* Baseline videos come from ``artifacts/baselines`` (random / NOOP / right+A).
* If any final episode clears the level, its full video is kept and marked.

Videos and weights stay on X: and are not committed to Git.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "src"))

from mario_rl.agent import DQNAgent  # noqa: E402
from mario_rl.config import load_config  # noqa: E402
from mario_rl.envs import make_env  # noqa: E402
from mario_rl.evaluate import run_episode  # noqa: E402
from mario_rl.train import epsilon_by_step  # noqa: E402,F401
from mario_rl.utils import load_checkpoint, sha256_file  # noqa: E402

OUT = ROOT / "report" / "videos"
RUNS = [f"formal_{algo}_seed{s}" for s in (0, 1, 2) for algo in ("double_dqn", "dqn")]
STAGES = [(100_000, "early"), (500_000, "mid"), (1_000_000, "late")]


def record(env, cfg, ckpt: Path, video: Path, seed: int = 0) -> dict:
    agent = DQNAgent(env.action_space.n, (cfg.preprocess.stack, cfg.preprocess.gray_size, cfg.preprocess.gray_size), cfg.agent)
    load_checkpoint(ckpt, agent, restore_rng=False)
    rec = run_episode(env, agent, cfg, seed=seed, epsilon=0.0, record_path=video)
    rec["checkpoint"] = str(ckpt)
    rec["checkpoint_sha256"] = sha256_file(ckpt)
    rec["video_sha256"] = sha256_file(video) if video.exists() else None
    return rec


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    index = {"rule": "seed0 stage videos; all six final 1M episodes; greedy; pre-defined", "records": []}
    for run_id in RUNS:
        run_dir = ROOT / "runs" / run_id
        if not (run_dir / "checkpoints" / "final.pt").exists():
            print("skip missing", run_id)
            continue
        cfg = load_config(run_dir / "config.yaml")
        env = make_env(cfg.env.env_id, cfg.env.action_set, render_mode="rgb_array")
        # stage videos only for seed 0 of each algorithm
        if run_id.endswith("seed0"):
            for step, name in STAGES:
                ckpt = run_dir / "checkpoints" / f"step_{step:09d}.pt"
                if ckpt.exists():
                    video = OUT / f"{name}_{run_id}_step{step}.mp4"
                    rec = record(env, cfg, ckpt, video)
                    rec.update({"run_id": run_id, "stage": name, "agent_step": step})
                    index["records"].append(rec)
                    print(name, run_id, rec["max_x_pos"], rec["failure_reason"])
        video = OUT / f"final_{run_id}.mp4"
        rec = record(env, cfg, run_dir / "checkpoints" / "final.pt", video)
        rec.update({"run_id": run_id, "stage": "final", "agent_step": 1_000_000})
        index["records"].append(rec)
        print("final", run_id, rec["max_x_pos"], rec["clear"], rec["failure_reason"])
        env.close()
    (OUT / "video_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT / "video_index.json")


if __name__ == "__main__":
    main()
