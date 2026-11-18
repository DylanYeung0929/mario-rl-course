"""Unit-level acceptance checks for replay, TD targets, updates and checkpoints.

These checks are intentionally independent from training: they use synthetic
batches with known answers so that code-to-algorithm correspondence can be
verified before spending hours of environment interaction.

Usage:
    PYTHONPATH=src .venv/Scripts/python.exe scripts/check_pipeline.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mario_rl.agent import DQNAgent, compute_td_targets  # noqa: E402
from mario_rl.config import AgentConfig  # noqa: E402
from mario_rl.model import QNetwork  # noqa: E402
from mario_rl.preprocess import FrameStack  # noqa: E402
from mario_rl.replay import ReplayBuffer  # noqa: E402
from mario_rl.utils import load_checkpoint, save_checkpoint  # noqa: E402

RESULTS: dict = {}


def check(name: str, ok: bool, detail=None) -> None:
    RESULTS[name] = {"ok": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f" :: {detail}"))
    if not ok:
        raise AssertionError(name)


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)

    # ---------------------------------------------------------------- model
    net = QNetwork(7)
    x = torch.zeros(2, 4, 84, 84)
    y = net(x)
    check("cnn_output_shape", tuple(y.shape) == (2, 7), tuple(y.shape))
    check("cnn_param_count", net.n_parameters() > 0, net.n_parameters())

    # ------------------------------------------------------------ TD targets
    online = torch.tensor([[0.0, 2.0, 0.0], [1.0, 0.0, 0.0]])
    target = torch.tensor([[5.0, 1.0, 9.0], [7.0, 8.0, 0.0]])
    rewards = torch.tensor([0.0, 1.0])
    terminated = torch.tensor([0.0, 0.0])
    dbl = compute_td_targets(rewards, terminated, online, target, 0.5, True)
    dqn = compute_td_targets(rewards, terminated, online, target, 0.5, False)
    check("double_dqn_target_known_values", torch.allclose(dbl, torch.tensor([0.5, 4.5])), dbl.tolist())
    check("dqn_target_known_values", torch.allclose(dqn, torch.tensor([4.5, 5.0])), dqn.tolist())
    term = compute_td_targets(rewards, torch.tensor([1.0, 0.0]), online, target, 0.5, True)
    check("terminated_mask_stops_bootstrap", torch.allclose(term, torch.tensor([0.0, 4.5])), term.tolist())

    agent = DQNAgent(3, (4, 84, 84), AgentConfig(device="cpu", double_dqn=True))
    check("target_network_frozen", all(not p.requires_grad for p in agent.target.parameters()))
    with torch.no_grad():
        for p in agent.online.parameters():
            p.add_(0.01)
    agent.sync_target()
    same = all(torch.equal(a, b) for a, b in zip(agent.online.parameters(), agent.target.parameters()))
    check("target_sync_copies_weights", same)

    # -------------------------------------------------------------- updating
    replay = ReplayBuffer(64, (4, 84, 84))
    rng = np.random.default_rng(0)
    for i in range(64):
        o = rng.integers(0, 256, (4, 84, 84), dtype=np.uint8)
        n = rng.integers(0, 256, (4, 84, 84), dtype=np.uint8)
        replay.push(o, int(rng.integers(3)), float(rng.normal()), n, i % 17 == 0, i % 23 == 0)
    batch = replay.sample(8, rng)
    check("replay_sample_dtypes", batch["obs"].dtype == np.uint8 and batch["action"].dtype == np.int64)
    check("replay_sample_shapes", batch["obs"].shape == (8, 4, 84, 84), batch["obs"].shape)
    check(
        "replay_uint8_and_termination_separate",
        replay.obs.dtype == np.uint8 and replay.terminated.dtype == np.uint8 and replay.truncated.dtype == np.uint8,
    )

    before_online = [p.detach().clone() for p in agent.online.parameters()]
    before_target = [p.detach().clone() for p in agent.target.parameters()]
    stats = agent.update(batch, collect_stats=True)
    check("loss_finite", np.isfinite(stats["loss"]), stats)
    check("grad_norm_finite", np.isfinite(stats["grad_norm_preclip"]), stats["grad_norm_preclip"])
    online_changed = any(not torch.equal(a, b) for a, b in zip(before_online, agent.online.parameters()))
    target_unchanged = all(torch.equal(a, b) for a, b in zip(before_target, agent.target.parameters()))
    check("gradient_updates_online_only", online_changed and target_unchanged)

    # ---------------------------------------------------------- frame stack
    stack = FrameStack(4, 4)
    f = np.arange(16, dtype=np.uint8).reshape(4, 4)
    stack.reset(f)
    check("stack_reset_fills_all_slots", np.array_equal(stack.get(), np.stack([f] * 4)))
    seq = [f + i for i in range(1, 5)]
    for s in seq:
        stack.push(s)
    check(
        "stack_shift_order",
        np.array_equal(stack.get(), np.stack(seq)),
        stack.get().reshape(4, -1)[:, 0].tolist(),
    )

    # ---------------------------------------------------------- checkpoints
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ckpt.pt"
        state = {"agent_step": 123, "env_frames": 456, "updates": 7}
        sha = save_checkpoint(path, agent, state, {"agent": {"gamma": 0.99}})
        check("checkpoint_sha256", len(sha) == 64, sha[:12])
        q_before = agent.q_values(np.zeros((4, 84, 84), dtype=np.uint8)).detach()
        agent2 = DQNAgent(3, (4, 84, 84), AgentConfig(device="cpu", double_dqn=True))
        payload = load_checkpoint(path, agent2)
        q_after = agent2.q_values(np.zeros((4, 84, 84), dtype=np.uint8)).detach()
        check("checkpoint_roundtrip_weights", torch.allclose(q_before, q_after))
        check("checkpoint_roundtrip_state", payload["train_state"]["agent_step"] == 123, payload["train_state"])

    RESULTS["device"] = torch.cuda.is_available()
    RESULTS["torch"] = torch.__version__
    out = ROOT / "artifacts" / "pipeline_check"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pipeline_check.json", "w", encoding="utf-8") as fh:
        json.dump({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": RESULTS}, fh, indent=2)
    print("\nALL PIPELINE CHECKS PASSED")


if __name__ == "__main__":
    main()
