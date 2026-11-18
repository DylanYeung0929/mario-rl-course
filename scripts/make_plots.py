"""Regenerate all figures from raw JSONL logs.

Curves show the raw values and a smoothed overlay; the smoothing window is
written in the legend so that figures remain interpretable.  Nothing here is
hand-edited: every point comes from the run logs.

Usage:
    PYTHONPATH=src .venv/Scripts/python.exe scripts/make_plots.py --runs runs/run_a runs/run_b
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(x) < window:
        return x.copy()
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="valid")


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def plot_run(run_dir: Path) -> None:
    out = run_dir / "figures"
    episodes = read_jsonl(run_dir / "episodes.jsonl")
    updates = read_jsonl(run_dir / "updates.jsonl")
    evals = read_jsonl(run_dir / "eval_summary.jsonl")

    if episodes:
        steps = np.array([e["agent_step_end"] for e in episodes], dtype=float)
        ret = np.array([e["raw_return"] for e in episodes], dtype=float)
        mx = np.array([e["max_x_pos"] for e in episodes], dtype=float)
        clear = np.array([e["clear"] for e in episodes], dtype=bool)
        w = min(20, max(1, len(ret) // 10))
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        axes[0].plot(steps, ret, color="#9bb7d4", lw=0.8, alpha=0.7, label="raw")
        if len(ret) > w:
            axes[0].plot(steps[w - 1 :], rolling_mean(ret, w), color="#1f4e79", lw=1.8, label=f"rolling mean (w={w})")
        axes[0].set_ylabel("episode raw return")
        axes[0].legend(loc="best")
        axes[0].grid(alpha=0.25)
        axes[1].plot(steps, mx, color="#c98b3c", lw=0.9, alpha=0.75, label="raw")
        if len(mx) > w:
            axes[1].plot(steps[w - 1 :], rolling_mean(mx, w), color="#8c4a00", lw=1.8, label=f"rolling mean (w={w})")
        axes[1].scatter(steps[clear], mx[clear], s=18, color="#2e7d32", label="clear", zorder=3)
        axes[1].set_ylabel("max x position")
        axes[1].set_xlabel("agent decision step")
        axes[1].legend(loc="best")
        axes[1].grid(alpha=0.25)
        save(fig, out / "episode_curves.png")

    if updates:
        u = [x["update"] for x in updates]
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
        series = [
            ("loss", "Huber loss"),
            ("q_mean", "mean Q"),
            ("td_abs_mean", "|TD error|"),
            ("grad_norm_preclip", "grad norm (pre-clip)"),
        ]
        w = min(50, max(1, len(u) // 20))
        for ax, (key, label) in zip(axes.flat, series):
            vals = np.array([x[key] for x in updates], dtype=float)
            ax.plot(u, vals, lw=0.6, alpha=0.45, color="#777777", label="raw")
            if len(vals) > w:
                ax.plot(u[w - 1 :], rolling_mean(vals, w), lw=1.6, color="#1f4e79", label=f"rolling mean (w={w})")
            ax.set_title(label, fontsize=9)
            ax.grid(alpha=0.25)
        axes[0, 0].legend(fontsize=7)
        axes[1, 0].set_xlabel("optimizer update")
        axes[1, 1].set_xlabel("optimizer update")
        save(fig, out / "update_curves.png")

    if evals:
        steps = [e["agent_step"] for e in evals]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].plot(steps, [e["max_x_pos"]["mean"] for e in evals], marker="o")
        axes[0].fill_between(
            steps,
            [e["max_x_pos"]["mean"] - e["max_x_pos"]["std"] for e in evals],
            [e["max_x_pos"]["mean"] + e["max_x_pos"]["std"] for e in evals],
            alpha=0.2,
        )
        axes[0].set_title("eval max x position")
        axes[0].set_xlabel("agent decision step")
        axes[0].grid(alpha=0.25)
        axes[1].plot(steps, [e["raw_return"]["mean"] for e in evals], marker="o", color="#8c4a00")
        axes[1].set_title("eval raw return")
        axes[1].set_xlabel("agent decision step")
        axes[1].grid(alpha=0.25)
        save(fig, out / "eval_curves.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    for r in args.runs:
        plot_run(Path(r))


if __name__ == "__main__":
    main()
