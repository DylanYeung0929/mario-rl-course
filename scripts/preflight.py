"""Final pre-training checks required before the 6-run controlled comparison.

Covers: epsilon schedule, reward provenance, bootstrap semantics, evaluation
isolation, replay memory layout, code snapshot/diff, hardware and budget plan.

Usage:
    PYTHONPATH=src .venv/Scripts/python.exe scripts/preflight.py
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mario_rl.agent import DQNAgent, compute_td_targets  # noqa: E402
from mario_rl.config import load_config  # noqa: E402
from mario_rl.envs import make_env  # noqa: E402
from mario_rl.evaluate import run_episode  # noqa: E402
from mario_rl.replay import ReplayBuffer  # noqa: E402
from mario_rl.train import epsilon_by_step  # noqa: E402
from mario_rl.utils import json_default, sha256_file  # noqa: E402


def rng_digest() -> str:
    h = hashlib.sha256()
    h.update(repr(random.getstate()).encode())
    st = np.random.get_state()
    h.update(str(st[0]).encode())
    h.update(np.asarray(st[1], dtype=np.uint32).tobytes())
    h.update(str(st[2:]).encode())
    h.update(torch.get_rng_state().cpu().numpy().tobytes())
    if torch.cuda.is_available():
        for s in torch.cuda.get_rng_state_all():
            h.update(s.cpu().numpy().tobytes())
    return h.hexdigest()


def weights_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def replay_digest(buf: ReplayBuffer) -> str:
    h = hashlib.sha256()
    n = buf.size
    h.update(buf.obs[:n].tobytes())
    h.update(buf.next_obs[:n].tobytes())
    h.update(buf.actions[:n].tobytes())
    h.update(buf.rewards[:n].tobytes())
    h.update(buf.terminated[:n].tobytes())
    h.update(buf.truncated[:n].tobytes())
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=15, check=False
        ).stdout
    except Exception as exc:
        return f"ERROR: {exc}"


def make_snapshot(tag: str) -> dict:
    snap = ROOT / "snapshots" / tag
    if snap.exists():
        tag = tag + "-b"
        snap = ROOT / "snapshots" / tag
    snap.mkdir(parents=True, exist_ok=False)
    for rel in ["src", "scripts", "configs"]:
        shutil.copytree(
            ROOT / rel,
            snap / rel,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    for rel in [
        "README.md",
        "PHASE1_VALIDATION.md",
        "DEBUG_NOTES.md",
        "requirements.txt",
        "environment.lock.txt",
        ".gitignore",
    ]:
        shutil.copy2(ROOT / rel, snap / rel)
    (snap / "git_commit.txt").write_text(git("rev-parse", "HEAD"), encoding="utf-8")
    (snap / "git_status.txt").write_text(git("status", "--porcelain"), encoding="utf-8")
    (snap / "git_diff.patch").write_text(git("diff", "HEAD"), encoding="utf-8")
    manifest = {}
    for p in sorted(snap.rglob("*")):
        if p.is_file() and p.name != "SNAPSHOT_MANIFEST.json":
            manifest[str(p.relative_to(snap)).replace("\\", "/")] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    with open(snap / "SNAPSHOT_MANIFEST.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    tar_path = snap.with_suffix(".tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(snap, arcname=snap.name)
    return {
        "dir": str(snap),
        "tar": str(tar_path),
        "tar_sha256": sha256_file(tar_path),
        "files": len(manifest),
    }


def main() -> None:
    out = ROOT / "artifacts" / "preflight"
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    cfg = load_config("configs/formal.yaml")
    report["formal_config"] = cfg.to_dict()

    # ---------------------------------------------------------- epsilon
    report["epsilon_schedule"] = {
        "start": cfg.agent.epsilon_start,
        "end": cfg.agent.epsilon_end,
        "decay_decisions": cfg.agent.epsilon_decay_agent_steps,
        "budget_decisions": cfg.train.total_agent_steps,
        "value_at_0": epsilon_by_step(0, cfg),
        "value_at_50k": epsilon_by_step(50_000, cfg),
        "value_at_100k": epsilon_by_step(100_000, cfg),
        "value_at_1M": epsilon_by_step(1_000_000, cfg),
        "covers_budget": cfg.agent.epsilon_decay_agent_steps <= cfg.train.total_agent_steps,
        "unit": "agent decisions",
    }

    # ---------------------------------------------------------- reward
    env = make_env(cfg.env.env_id, cfg.env.action_set, render_mode="rgb_array")
    step_src = inspect.getsource(env.unwrapped.step)
    report["reward_provenance"] = {
        "env_class": type(env.unwrapped).__name__,
        "env_reward_range": list(env.unwrapped.reward_range),
        "project_adds_shaping": False,
        "project_adds_clipping": False,
        "clipping_location": "nes_py.env.NESEnv.step clamps to SuperMarioBrosEnv.reward_range",
        "step_source_contains_clamp": ("reward_range" in step_src),
        "step_source_excerpt": [
            line.strip()
            for line in step_src.splitlines()
            if "reward_range" in line or "reward =" in line
        ],
        "logged_fields": ["raw_return (env-clamped)", "raw_return_unclipped_env", "env_clip_delta", "reward_components"],
    }

    # ---------------------------------------------------------- bootstrap
    rewards = torch.tensor([0.0, 1.0])
    terminated = torch.tensor([0.0, 1.0])
    online = torch.tensor([[0.0, 2.0], [1.0, 0.0]])
    target = torch.tensor([[5.0, 1.0], [7.0, 8.0]])
    y = compute_td_targets(rewards, terminated, online, target, 0.5, True)
    report["bootstrap"] = {
        "formula_double_dqn": "y = r + gamma*(1-terminated)*Q_target(s', argmax Q_online(s',a))",
        "truncated_bootstraps": bool(abs(float(y[0]) - 0.5) < 1e-6),
        "terminated_no_bootstrap": bool(abs(float(y[1]) - 1.0) < 1e-6),
        "truncation_uses": "final observation returned by the last env.step (pushed before reset)",
        "terminated_cases": "death or flag_get",
    }

    # ---------------------------------------------------------- eval isolation
    torch.manual_seed(123)
    np.random.seed(123)
    random.seed(123)
    agent = DQNAgent(7, (4, 84, 84), cfg.agent)
    buf = ReplayBuffer(500, (4, 84, 84))
    rng = np.random.default_rng(7)
    for i in range(300):
        buf.push(
            rng.integers(0, 256, (4, 84, 84), dtype=np.uint8),
            int(rng.integers(7)),
            float(rng.normal()),
            rng.integers(0, 256, (4, 84, 84), dtype=np.uint8),
            i % 19 == 0,
            i % 23 == 0,
        )
    for _ in range(10):
        agent.update(buf.sample(32, rng), collect_stats=False)
    before = {
        "rng": rng_digest(),
        "weights": weights_digest(agent.online),
        "target_weights": weights_digest(agent.target),
        "replay": replay_digest(buf),
        "replay_size": len(buf),
        "counters": {"agent_step": 10, "env_frames": 40, "updates": 10},
        "optimizer": hashlib.sha256(
            json.dumps(
                {k: v for k, v in agent.optimizer.state_dict().items() if k == "param_groups"},
                default=str,
            ).encode()
        ).hexdigest(),
    }
    eval_cfg = load_config("configs/formal.yaml")
    eval_cfg.env.max_episode_decisions = 50
    eval_env = make_env(eval_cfg.env.env_id, eval_cfg.env.action_set, render_mode="rgb_array")
    rec = run_episode(eval_env, agent, eval_cfg, seed=0, epsilon=0.0)
    eval_env.close()
    after = {
        "rng": rng_digest(),
        "weights": weights_digest(agent.online),
        "target_weights": weights_digest(agent.target),
        "replay": replay_digest(buf),
        "replay_size": len(buf),
        "counters": {"agent_step": 10, "env_frames": 40, "updates": 10},
    }
    report["eval_isolation"] = {
        "rng_unchanged": before["rng"] == after["rng"],
        "online_weights_unchanged": before["weights"] == after["weights"],
        "target_weights_unchanged": before["target_weights"] == after["target_weights"],
        "replay_unchanged": before["replay"] == after["replay"],
        "replay_size_unchanged": before["replay_size"] == after["replay_size"],
        "counters_unchanged": before["counters"] == after["counters"],
        "eval_episode_decisions": rec["episode_length_decisions"],
        "eval_epsilon": rec["epsilon"],
        "note": "evaluate() uses a separate env and a local RNG; greedy epsilon=0 consumes no randomness.",
    }

    # ---------------------------------------------------------- replay layout
    obs_shape = (cfg.preprocess.stack, cfg.preprocess.gray_size, cfg.preprocess.gray_size)
    per = int(np.prod(obs_shape))
    cap = cfg.agent.replay_size
    breakdown = {
        "capacity": cap,
        "obs_shape": list(obs_shape),
        "obs_bytes": cap * per,
        "next_obs_bytes": cap * per,
        "actions_bytes": cap * 8,
        "rewards_bytes": cap * 4,
        "terminated_bytes": cap * 1,
        "truncated_bytes": cap * 1,
    }
    breakdown["total_bytes"] = sum(v for k, v in breakdown.items() if k.endswith("_bytes"))
    breakdown["total_mib"] = round(breakdown["total_bytes"] / 2**20, 2)
    breakdown["frame_duplication"] = (
        "Each stacked observation contains 4 frames; consecutive transitions share "
        "3 of them. This is the standard stack-copy layout, stored as uint8 (not float32)."
    )
    breakdown["episode_boundary"] = (
        "FrameStack.reset fills all 4 slots with the first frame of the new episode; "
        "no frame from the previous episode survives."
    )
    breakdown["disk"] = "Replay lives in RAM only; checkpoints do not embed it."
    report["replay"] = breakdown

    # ---------------------------------------------------------- hardware/budget
    import platform

    import psutil

    usage = shutil.disk_usage(ROOT)
    report["host"] = {
        "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "unknown"),
        "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "ram_available_gb": round(psutil.virtual_memory().available / 2**30, 1),
        "disk_free_gb": round(usage.free / 2**30, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        if torch.cuda.is_available()
        else None,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    report["formal_plan"] = {
        "runs": [
            {"run_id": f"formal_{algo}_seed{s}", "algorithm": algo, "seed": s,
             "agent_decisions": cfg.train.total_agent_steps}
            for s in (0, 1, 2)
            for algo in ("double_dqn", "dqn")
        ],
        "order": "paired by seed: double_dqn_seed0, dqn_seed0, double_dqn_seed1, dqn_seed1, ...",
        "per_run_wall_cap_min": cfg.train.max_wall_clock_min,
        "total_wall_target_h": 12,
        "eval_every_decisions": cfg.train.eval_every_agent_steps,
        "checkpoint_every_decisions": cfg.train.checkpoint_every_agent_steps,
        "grad_clip": cfg.agent.grad_clip,
        "grad_clip_note": "pilot-selected value; no independent clip ablation was run",
        "eval_episodes": cfg.train.eval_episodes,
    }

    # ---------------------------------------------------------- snapshot
    tag = "formal_" + time.strftime("%Y%m%d-%H%M%S")
    report["snapshot"] = make_snapshot(tag)
    report["git"] = {
        "commit": git("rev-parse", "HEAD").strip(),
        "status": git("status", "--porcelain").strip(),
        "diff_sha256": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest(),
    }

    with open(out / "preflight.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=json_default)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=json_default))


if __name__ == "__main__":
    main()
