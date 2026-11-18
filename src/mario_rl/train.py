"""Training entry point for DQN / Double DQN on Super Mario Bros 1-1.

Run from the project root:
    PYTHONPATH=src .venv/Scripts/python.exe -m mario_rl.train --config configs/base.yaml

Counters are kept deliberately separate:
    agent_step  : one action selection = one "decision step"
    env_frames  : raw NES frames advanced (agent_step * frame_skip, minus early stops)
    updates     : optimizer steps
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import gymnasium as gym
import numpy as np
import torch

from .agent import DQNAgent
from .config import Config, load_config, save_config
from .envs import action_meanings, env_metadata, make_env
from .evaluate import evaluate, summarize
from .preprocess import FrameStack, preprocess_frame
from .replay import ReplayBuffer
from .utils import (
    JsonlWriter,
    ResourceMonitor,
    json_default,
    now_iso,
    save_checkpoint,
    set_global_seed,
    setup_logging,
    sha256_file,
    timestamp_tag,
)

REWARD_COMPONENTS = ("progress", "time", "score", "coins", "powerup", "completion", "death")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DQN / Double DQN on Super Mario Bros 1-1")
    p.add_argument("--config", default="configs/base.yaml")
    p.add_argument("--run-id", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--total-steps", type=int, default=None, help="agent decision steps")
    p.add_argument("--max-wall-min", type=float, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--checkpoint-every", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--out-root", default=None)
    p.add_argument("--double-dqn", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--resume", default=None, help="checkpoint path to resume from")
    return p.parse_args()


def epsilon_by_step(step: int, cfg: Config) -> float:
    a = cfg.agent
    if step >= a.epsilon_decay_agent_steps:
        return float(a.epsilon_end)
    frac = step / max(a.epsilon_decay_agent_steps, 1)
    return float(a.epsilon_start + frac * (a.epsilon_end - a.epsilon_start))


def gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
    }
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["device_capability"] = torch.cuda.get_device_capability(0)
        info["total_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    return info


def versions_info() -> dict[str, Any]:
    import gymnasium
    import nes_py
    import psutil
    import sys

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "gymnasium": gymnasium.__version__,
        "gym_super_mario_bros": "9.1.0",
        "nes_py": getattr(nes_py, "__version__", "unknown"),
        "opencv": cv2.__version__,
        "psutil": psutil.__version__,
        "platform": os.name,
    }


def code_manifest(root: Path) -> dict[str, str]:
    files = sorted(list((root / "src").rglob("*.py")) + list((root / "scripts").rglob("*.py")))
    return {str(f.relative_to(root)).replace("\\", "/"): sha256_file(f) for f in files}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=json_default)


def git_identity(root: Path) -> dict[str, Any]:
    """Record the exact code version used by a run (no push, read-only)."""
    import subprocess

    def run(*cmd: str) -> str:
        try:
            return subprocess.run(
                cmd, cwd=root, capture_output=True, text=True, timeout=10, check=False
            ).stdout.strip()
        except Exception as exc:
            return f"ERROR: {exc}"

    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty_status": run("git", "status", "--porcelain"),
        "diff_stat": run("git", "diff", "--stat"),
    }


def save_run_metadata(run_dir: Path, cfg: Config, args: argparse.Namespace, env) -> None:
    root = Path(__file__).resolve().parents[2]
    write_json(run_dir / "versions.json", versions_info())
    write_json(run_dir / "gpu.json", gpu_info())
    write_json(run_dir / "env.json", env_metadata(env))
    write_json(run_dir / "config.json", cfg.to_dict())
    save_config(cfg, run_dir / "config.yaml")
    write_json(run_dir / "code_sha256.json", code_manifest(root))
    write_json(run_dir / "git_identity.json", git_identity(root))
    write_json(
        run_dir / "run_identity.json",
        {
            "run_id": run_dir.name,
            "started_at": now_iso(),
            "config_sha256": sha256_file(run_dir / "config.json"),
            "purpose": "controlled comparison DQN vs Double DQN on SuperMarioBros-1-1-v0",
            "algorithm": "double_dqn" if cfg.agent.double_dqn else "dqn",
            "seed": cfg.train.seed,
            "budget_agent_decisions": cfg.train.total_agent_steps,
        },
    )
    (run_dir / "command.txt").write_text(" ".join([Path(os.sys.executable).name, *os.sys.argv]) + "\n", encoding="utf-8")
    replay_mb = ReplayBuffer.memory_bytes(cfg.agent.replay_size) / 2**20
    (run_dir / "replay_memory.txt").write_text(
        f"capacity transitions: {cfg.agent.replay_size}\n"
        f"obs shape: ({cfg.preprocess.stack}, {cfg.preprocess.gray_size}, {cfg.preprocess.gray_size}) uint8\n"
        f"estimated RAM: {replay_mb:.1f} MiB\n",
        encoding="utf-8",
    )
    write_json(run_dir / "cli_args.json", {k: v for k, v in vars(args).items()})


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.total_steps is not None:
        cfg.train.total_agent_steps = args.total_steps
    if args.max_wall_min is not None:
        cfg.train.max_wall_clock_min = args.max_wall_min
    if args.eval_every is not None:
        cfg.train.eval_every_agent_steps = args.eval_every
    if args.checkpoint_every is not None:
        cfg.train.checkpoint_every_agent_steps = args.checkpoint_every
    if args.device is not None:
        cfg.agent.device = args.device
    if args.out_root is not None:
        cfg.train.out_root = args.out_root
    if args.double_dqn is not None:
        cfg.agent.double_dqn = args.double_dqn

    algo = "double_dqn" if cfg.agent.double_dqn else "dqn"
    run_id = args.run_id or f"{algo}_seed{cfg.train.seed}_{timestamp_tag()}"
    run_dir = Path(cfg.train.out_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir / "stdout.log")
    print(f"[{now_iso()}] run_id={run_id} double_dqn={cfg.agent.double_dqn}")
    print(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2))

    set_global_seed(cfg.train.seed)
    rng_act = np.random.default_rng(cfg.train.seed + 1_000_003)
    rng_replay = np.random.default_rng(cfg.train.seed + 2_000_003)
    device = torch.device(cfg.agent.device)

    env = make_env(cfg.env.env_id, cfg.env.action_set, render_mode=None)
    eval_env = make_env(cfg.env.env_id, cfg.env.action_set, render_mode="rgb_array")
    save_run_metadata(run_dir, cfg, args, env)
    print("action meanings:", action_meanings(env))

    obs_shape = (cfg.preprocess.stack, cfg.preprocess.gray_size, cfg.preprocess.gray_size)
    agent = DQNAgent(env.action_space.n, obs_shape, cfg.agent)
    replay = ReplayBuffer(cfg.agent.replay_size, obs_shape)
    print(f"device={agent.device} params={agent.online.n_parameters():,} replay={ReplayBuffer.memory_bytes(cfg.agent.replay_size)/2**20:.1f} MiB")

    train_state: dict[str, Any] = {
        "agent_step": 0,
        "env_frames": 0,
        "updates": 0,
        "episodes": 0,
        "best_max_x": 0,
        "best_clear_rate": 0.0,
        "seed": cfg.train.seed,
        "double_dqn": cfg.agent.double_dqn,
    }
    if args.resume:
        from .utils import load_checkpoint

        payload = load_checkpoint(args.resume, agent)
        train_state.update(payload.get("train_state", {}))
        if "rng_act" in train_state:
            rng_act.bit_generator.state = train_state["rng_act"]
        if "rng_replay" in train_state:
            rng_replay.bit_generator.state = train_state["rng_replay"]
        print(f"[resume] loaded {args.resume} at agent_step={train_state['agent_step']}")
        print("[resume] replay buffer is NOT restored; warmup will be repeated (documented limitation)")

    episode_writer = JsonlWriter(run_dir / "episodes.jsonl")
    update_writer = JsonlWriter(run_dir / "updates.jsonl")
    eval_writer = JsonlWriter(run_dir / "eval_episodes.jsonl")
    eval_summary_writer = JsonlWriter(run_dir / "eval_summary.jsonl")
    checkpoint_writer = JsonlWriter(run_dir / "checkpoints.jsonl")
    monitor = ResourceMonitor(run_dir / "resources.jsonl", interval=10.0, device=agent.device)
    monitor.start()

    # ------------------------------------------------------------- rollout state
    raw, info = env.reset(seed=cfg.train.seed)
    stack = FrameStack(cfg.preprocess.stack, cfg.preprocess.gray_size)
    stack.reset(preprocess_frame(raw, cfg.preprocess.gray_size))

    ep_return = 0.0
    ep_unclipped_return = 0.0
    ep_components = {k: 0.0 for k in REWARD_COMPONENTS}
    ep_decisions = 0
    ep_frames = 0
    ep_max_x = int(info.get("x_pos_max", info.get("x_pos", 0)))
    ep_actions = np.zeros(env.action_space.n, dtype=np.int64)
    episode_start_wall = time.time()
    episode_start_step = train_state["agent_step"]

    t_start = time.time()
    t_env = t_act = t_pre = t_update = 0.0
    last_eps = 0.0
    stop_reason = "completed"
    total_steps = cfg.train.total_agent_steps
    last_checkpoint_step = -1

    print(f"[{now_iso()}] training from step {train_state['agent_step']} to {total_steps}")

    try:
        while train_state["agent_step"] < total_steps:
            if cfg.train.max_wall_clock_min > 0 and (time.time() - t_start) / 60.0 >= cfg.train.max_wall_clock_min:
                stop_reason = "wall_clock"
                break

            eps = epsilon_by_step(train_state["agent_step"], cfg)
            last_eps = eps

            t0 = time.perf_counter()
            action = agent.select_action(stack.get(), eps, rng_act)
            t_act += time.perf_counter() - t0
            ep_actions[action] += 1

            terminated = truncated = False
            step_reward = 0.0
            t0 = time.perf_counter()
            for _ in range(cfg.env.frame_skip):
                raw, reward, terminated, truncated, info = env.step(action)
                step_reward += float(reward)
                ep_return += float(reward)
                # Environment-internal unclipped sum (before the env's own
                # [-15, 15] per-frame clamp); this project does NOT clip or
                # shape rewards itself.
                ep_unclipped_return += float(info.get("reward_total_unclipped", reward))
                ep_frames += 1
                train_state["env_frames"] += 1
                for k in REWARD_COMPONENTS:
                    ep_components[k] += float(info["reward_components"].get(k, 0.0))
                ep_max_x = max(ep_max_x, int(info.get("x_pos_max", 0)), int(info.get("x_pos", 0)))
                if terminated or truncated:
                    break
            t_env += time.perf_counter() - t0

            t0 = time.perf_counter()
            next_pre = preprocess_frame(raw, cfg.preprocess.gray_size)
            t_pre += time.perf_counter() - t0

            obs_stack = stack.get().copy()
            next_stack = stack.push(next_pre).copy()
            ep_decisions += 1
            train_state["agent_step"] += 1

            limit_reached = ep_decisions >= cfg.env.max_episode_decisions and not (terminated or truncated)
            truncated_by_limit = bool(truncated or limit_reached)
            if truncated_by_limit and not terminated:
                # `raw` is the final observation returned by the last env.step
                # above.  It is pushed into `next_stack` BEFORE the episode
                # reset below, so the TD target bootstraps from the real final
                # observation, never from the reset frame.
                pass
            replay.push(obs_stack, action, step_reward, next_stack, terminated, truncated_by_limit)

            # ------------------------------------------------------- learning
            if (
                len(replay) >= cfg.agent.warmup_agent_steps
                and train_state["agent_step"] % cfg.agent.train_every == 0
            ):
                t0 = time.perf_counter()
                batch = replay.sample(cfg.agent.batch_size, rng_replay)
                want_stats = (train_state["updates"] + 1) % cfg.train.log_update_every == 0
                stats = agent.update(batch, collect_stats=want_stats)
                t_update += time.perf_counter() - t0
                train_state["updates"] += 1
                if train_state["updates"] % cfg.agent.target_sync_updates == 0:
                    agent.sync_target()
                if want_stats:
                    update_writer.write(
                        {
                            "ts": now_iso(),
                            "agent_step": train_state["agent_step"],
                            "update": train_state["updates"],
                            "env_frames": train_state["env_frames"],
                            "epsilon": round(eps, 6),
                            "lr": cfg.agent.lr,
                            "replay_size": len(replay),
                            "target_sync_updates": cfg.agent.target_sync_updates,
                            "target_sync_count": train_state["updates"] // cfg.agent.target_sync_updates,
                            "update_time_ms": round((time.perf_counter() - t0) * 1000, 3),
                            **{
                                k: (bool(v) if isinstance(v, bool) else round(v, 6))
                                for k, v in stats.items()
                            },
                        }
                    )

            # ------------------------------------------------------- episode end
            done = terminated or truncated_by_limit
            if done:
                flag = bool(info.get("flag_get", False))
                death = bool(info.get("is_dead", False) or info.get("is_dying", False))
                reason = "clear" if flag else ("death" if (terminated or death) else "timeout")
                train_state["episodes"] += 1
                episode_writer.write(
                    {
                        "ts": now_iso(),
                        "episode": train_state["episodes"],
                        "agent_step_start": episode_start_step,
                        "agent_step_end": train_state["agent_step"],
                        "env_frames_end": train_state["env_frames"],
                        "raw_return": round(ep_return, 4),
                        "raw_return_unclipped_env": round(ep_unclipped_return, 4),
                        "env_clip_delta": round(ep_return - ep_unclipped_return, 4),
                        "reward_components": {k: round(v, 4) for k, v in ep_components.items()},
                        "max_x_pos": int(ep_max_x),
                        "clear": flag,
                        "death": death,
                        "failure_reason": reason,
                        "episode_length_decisions": ep_decisions,
                        "episode_length_frames": ep_frames,
                        "epsilon_last": round(eps, 6),
                        "action_counts": ep_actions.tolist(),
                        "bootstrap_on_truncation": bool(truncated_by_limit and not terminated),
                        "episode_wall_s": round(time.time() - episode_start_wall, 3),
                    }
                )
                train_state["best_max_x"] = max(train_state["best_max_x"], int(ep_max_x))

                raw, info = env.reset(seed=cfg.train.seed + train_state["episodes"])
                stack.reset(preprocess_frame(raw, cfg.preprocess.gray_size))
                ep_return = 0.0
                ep_unclipped_return = 0.0
                ep_components = {k: 0.0 for k in REWARD_COMPONENTS}
                ep_decisions = 0
                ep_frames = 0
                ep_max_x = int(info.get("x_pos_max", info.get("x_pos", 0)))
                ep_actions = np.zeros(env.action_space.n, dtype=np.int64)
                episode_start_wall = time.time()
                episode_start_step = train_state["agent_step"]

            # ------------------------------------------------- periodic eval
            if (
                cfg.train.eval_every_agent_steps > 0
                and train_state["agent_step"] % cfg.train.eval_every_agent_steps == 0
            ):
                recs = evaluate(
                    eval_env,
                    agent,
                    cfg,
                    episodes=cfg.train.eval_episodes,
                    seeds=cfg.train.eval_seeds,
                    tag="periodic",
                )
                for rec in recs:
                    rec["agent_step"] = train_state["agent_step"]
                    rec["kind"] = "periodic"
                    eval_writer.write(rec)
                summary = summarize(recs)
                summary["agent_step"] = train_state["agent_step"]
                summary["kind"] = "periodic"
                eval_summary_writer.write(summary)
                print(
                    f"[eval] step={train_state['agent_step']} "
                    f"max_x={summary['max_x_pos']['mean']:.1f} "
                    f"return={summary['raw_return']['mean']:.1f} "
                    f"clear={summary['clear_rate']:.2f}"
                )
                if summary["max_x_pos"]["mean"] > train_state["best_max_x"] or summary["clear_rate"] > train_state["best_clear_rate"]:
                    train_state["best_max_x"] = max(train_state["best_max_x"], int(summary["max_x_pos"]["mean"]))
                    train_state["best_clear_rate"] = max(train_state["best_clear_rate"], float(summary["clear_rate"]))
                    save_checkpoint(
                        run_dir / "checkpoints" / "best.pt",
                        agent,
                        {**train_state, "epsilon": eps, "eval_summary": summary},
                        cfg.to_dict(),
                    )

            # --------------------------------------------------- periodic checkpoint
            if (
                cfg.train.checkpoint_every_agent_steps > 0
                and train_state["agent_step"] % cfg.train.checkpoint_every_agent_steps == 0
                and train_state["agent_step"] != last_checkpoint_step
            ):
                last_checkpoint_step = train_state["agent_step"]
                path = run_dir / "checkpoints" / f"step_{train_state['agent_step']:09d}.pt"
                train_state["rng_act"] = rng_act.bit_generator.state
                train_state["rng_replay"] = rng_replay.bit_generator.state
                sha = save_checkpoint(
                    path,
                    agent,
                    {**train_state, "epsilon": eps, "wall_elapsed_s": round(time.time() - t_start, 2)},
                    cfg.to_dict(),
                    extra={"run_id": run_id, "env_id": cfg.env.env_id},
                )
                checkpoint_writer.write(
                    {
                        "ts": now_iso(),
                        "path": str(path),
                        "sha256": sha,
                        "agent_step": train_state["agent_step"],
                        "env_frames": train_state["env_frames"],
                        "updates": train_state["updates"],
                    }
                )
                print(f"[ckpt] {path.name} sha256={sha[:12]}...")

    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("\n[interrupt] saving interrupted checkpoint ...")
    finally:
        # save whatever happened, including partial episode metrics in the summary
        train_state["rng_act"] = rng_act.bit_generator.state
        train_state["rng_replay"] = rng_replay.bit_generator.state
        wall = time.time() - t_start
        final_state = {
            **train_state,
            "epsilon": last_eps,
            "wall_elapsed_s": round(wall, 2),
            "stop_reason": stop_reason,
        }
        sha = save_checkpoint(
            run_dir / "checkpoints" / "final.pt",
            agent,
            final_state,
            cfg.to_dict(),
            extra={"run_id": run_id, "env_id": cfg.env.env_id},
        )
        checkpoint_writer.write(
            {
                "ts": now_iso(),
                "path": str(run_dir / "checkpoints" / "final.pt"),
                "sha256": sha,
                "agent_step": train_state["agent_step"],
                "env_frames": train_state["env_frames"],
                "updates": train_state["updates"],
                "stop_reason": stop_reason,
            }
        )

        # final independent evaluation + videos (frozen policy)
        try:
            recs = evaluate(
                eval_env,
                agent,
                cfg,
                episodes=cfg.train.eval_episodes,
                seeds=cfg.train.eval_seeds,
                record_dir=run_dir / "videos",
                tag="final",
            )
            for rec in recs:
                rec["agent_step"] = train_state["agent_step"]
                rec["kind"] = "final"
                eval_writer.write(rec)
            final_summary = summarize(recs)
            final_summary["agent_step"] = train_state["agent_step"]
            final_summary["kind"] = "final"
            eval_summary_writer.write(final_summary)
            write_json(run_dir / "final_eval.json", final_summary)
        except Exception as exc:  # evaluation failure must not hide the checkpoint
            print(f"[final-eval] failed: {exc}")
            final_summary = {"error": str(exc)}

        summary = {
            "run_id": run_id,
            "stop_reason": stop_reason,
            "units": {
                "agent_decisions": "one action selection (frame_skip raw frames, minus early stops)",
                "env_frames": "raw NES emulator frames advanced",
                "optimizer_updates": "one Adam step on a batch of 32 transitions",
                "target_sync_period": f"{cfg.agent.target_sync_updates} optimizer updates",
                "target_sync_period_decisions_approx": cfg.agent.target_sync_updates * cfg.agent.train_every,
                "epsilon_unit": "agent decisions",
            },
            "epsilon_schedule": {
                "start": cfg.agent.epsilon_start,
                "end": cfg.agent.epsilon_end,
                "decay_decisions": cfg.agent.epsilon_decay_agent_steps,
                "value_at_0": epsilon_by_step(0, cfg),
                "value_at_decay_end": epsilon_by_step(cfg.agent.epsilon_decay_agent_steps, cfg),
                "value_at_budget_end": epsilon_by_step(cfg.train.total_agent_steps, cfg),
            },
            "agent_steps": train_state["agent_step"],
            "agent_decisions": train_state["agent_step"],
            "env_frames": train_state["env_frames"],
            "updates": train_state["updates"],
            "episodes": train_state["episodes"],
            "wall_elapsed_s": round(wall, 2),
            "agent_steps_per_s": round(train_state["agent_step"] / max(wall, 1e-9), 2),
            "env_frames_per_s": round(train_state["env_frames"] / max(wall, 1e-9), 2),
            "updates_per_s": round(train_state["updates"] / max(wall, 1e-9), 2),
            "time_breakdown_s": {
                "env_step": round(t_env, 2),
                "action_selection": round(t_act, 2),
                "preprocess": round(t_pre, 2),
                "optimizer_update": round(t_update, 2),
            },
            "replay_size": len(replay),
            "final_checkpoint_sha256": sha,
            "final_eval": final_summary,
            "cfg": cfg.to_dict(),
        }
        write_json(run_dir / "run_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        monitor.stop()
        episode_writer.close()
        update_writer.close()
        eval_writer.close()
        eval_summary_writer.close()
        checkpoint_writer.close()
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
