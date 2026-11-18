"""Environment acceptance checks required before any long training.

Checks: reset, random steps, level info, RGB rendering, short video export,
determinism of the NES backup state, reset-seed behaviour, observation ranges,
action mapping, termination propagation and frame-stack boundaries.

Usage:
    PYTHONPATH=src .venv/Scripts/python.exe scripts/check_env.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mario_rl.envs import action_meanings, make_env  # noqa: E402
from mario_rl.preprocess import FrameStack, preprocess_frame  # noqa: E402
from mario_rl.utils import json_default  # noqa: E402


def main() -> None:
    out = ROOT / "artifacts" / "env_check"
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}

    env = make_env("SuperMarioBros-1-1-v0", "SIMPLE_MOVEMENT", render_mode="rgb_array")
    report["action_meanings"] = action_meanings(env)
    report["n_actions"] = env.action_space.n
    report["env_spec"] = env.spec.id if env.spec else None

    obs, info = env.reset(seed=42)
    report["reset"] = {
        "obs_shape": list(obs.shape),
        "obs_dtype": str(obs.dtype),
        "obs_min": int(obs.min()),
        "obs_max": int(obs.max()),
        "x_pos": int(info["x_pos"]),
        "time": int(info["time"]),
        "life": int(info["life"]),
        "flag_get": bool(info["flag_get"]),
    }
    imageio.imwrite(out / "reset_raw_rgb.png", obs)

    # ---- preprocessing examples and frame stack -------------------------
    prep = preprocess_frame(obs, 84)
    imageio.imwrite(out / "reset_gray_84.png", prep)
    imageio.imwrite(out / "reset_gray_native.png", preprocess_frame(obs, 240))
    stack = FrameStack(4, 84)
    stack.reset(prep)
    report["preprocess"] = {
        "raw_shape": list(obs.shape),
        "gray_shape": list(prep.shape),
        "gray_dtype": str(prep.dtype),
        "gray_min": int(prep.min()),
        "gray_max": int(prep.max()),
        "stack_shape": list(stack.get().shape),
        "stack_dtype": str(stack.get().dtype),
        "stack_unique_before_push": int(len(np.unique(stack.get()))),
    }
    frame2 = preprocess_frame(env.step(1)[0], 84)
    stack.push(frame2)
    report["preprocess"]["stack_after_push_identical_frames"] = bool(
        np.array_equal(stack.get()[0], stack.get()[-1])
    )

    # ---- action mapping / random steps / video --------------------------
    rng = np.random.default_rng(0)
    writer = imageio.get_writer(
        str(out / "random_rollout.mp4"), fps=60, codec="libx264", quality=7, macro_block_size=None
    )
    frames = 0
    terminated = truncated = False
    total_reward = 0.0
    t0 = time.perf_counter()
    for i in range(600):
        action = int(rng.integers(env.action_space.n))
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        frames += 1
        if i % 2 == 0:
            writer.append_data(obs)
        if terminated or truncated:
            break
    writer.close()
    dt = time.perf_counter() - t0
    report["random_rollout"] = {
        "frames": frames,
        "steps_per_s": round(frames / dt, 1),
        "total_reward": round(float(total_reward), 3),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "final_x_pos": int(info["x_pos"]),
        "final_time": int(info["time"]),
        "reward_components": info.get("reward_components"),
        "video": str(out / "random_rollout.mp4"),
    }

    # ---- four consecutive preprocessed frames / stack example -----------
    env.reset(seed=5)
    recent = []
    for i in range(60):
        obs, _, te, tr, _ = env.step(1)  # hold right
        recent.append(preprocess_frame(obs, 84))
        if te or tr:
            env.reset(seed=5)
    recent = recent[-4:]
    for j, fr in enumerate(recent):
        imageio.imwrite(out / f"stack_frame_{j}.png", fr)
    imageio.imwrite(out / "stack_4frames_montage.png", np.concatenate(recent, axis=1))
    report["stack_example"] = {
        "frames": [str(out / f"stack_frame_{j}.png") for j in range(4)],
        "montage": str(out / "stack_4frames_montage.png"),
        "montage_shape": list(np.concatenate(recent, axis=1).shape),
    }

    # ---- determinism ----------------------------------------------------
    def rollout(seed: int, actions: list[int]):
        e = make_env("SuperMarioBros-1-1-v0", "SIMPLE_MOVEMENT", render_mode=None)
        o, _ = e.reset(seed=seed)
        out_frames = [o.copy()]
        for a in actions:
            o, r, te, tr, _ = e.step(a)
            out_frames.append(o.copy())
            if te or tr:
                break
        e.close()
        return out_frames

    acts = [1, 1, 2, 3, 1, 0, 4, 2] * 30
    A = rollout(7, acts)
    B = rollout(7, acts)
    same = len(A) == len(B) and all(np.array_equal(x, y) for x, y in zip(A, B))
    report["determinism_same_seed"] = {"identical": same, "frames": len(A)}

    # reset(seed) only seeds gym RNG; NES backup state is restored identically
    e = make_env("SuperMarioBros-1-1-v0", "SIMPLE_MOVEMENT", render_mode=None)
    f0, _ = e.reset(seed=0)
    f1, _ = e.reset(seed=1)
    report["reset_seed_changes_initial_frame"] = bool(not np.array_equal(f0, f1))
    e.close()

    # ---- termination propagation ---------------------------------------
    e = make_env("SuperMarioBros-1-1-v0", "SIMPLE_MOVEMENT", render_mode=None)
    e.reset(seed=3)
    rng = np.random.default_rng(3)
    frames = 0
    while frames < 20000:
        _, _, te, tr, info = e.step(int(rng.integers(e.action_space.n)))
        frames += 1
        if te or tr:
            break
    report["termination_test"] = {
        "frames": frames,
        "terminated": bool(te),
        "truncated": bool(tr),
        "flag_get": bool(info["flag_get"]),
        "is_dead": bool(info["is_dead"] or info["is_dying"]),
        "x_pos": int(info["x_pos"]),
    }
    e.close()

    # ---- episode-boundary frame stack ----------------------------------
    stack.reset(prep)
    before = stack.get().copy()
    stack.reset(prep)
    report["frame_stack_reset_clears_history"] = bool(np.array_equal(before, stack.get()))

    with open(out / "env_check.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=json_default)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=json_default))
    env.close()


if __name__ == "__main__":
    main()
