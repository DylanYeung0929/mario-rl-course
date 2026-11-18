"""Aggregate the six formal runs into tables and report figures.

Main comparison = the frozen 1,000,000-decision checkpoint.
Supplementary = the best development-evaluation checkpoint per seed.

All figures are regenerated from raw JSONL logs.  Smoothing windows are written
into the legends.  Per-seed values are always shown alongside aggregates.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "report" / "figures"
DATA = ROOT / "report" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
COLORS = {"double_dqn": "#1f4e79", "dqn": "#c0504d"}
LABELS = {"double_dqn": "Double DQN", "dqn": "DQN"}
RUN_IDS = [f"formal_{algo}_seed{s}" for s in (0, 1, 2) for algo in ("double_dqn", "dqn")]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def rolling(x: np.ndarray, w: int) -> np.ndarray:
    if len(x) < w or w <= 1:
        return x.copy()
    return np.convolve(x, np.ones(w) / w, mode="valid")


def load_run(run_id: str) -> dict | None:
    d = RUNS / run_id
    summary_path = d / "run_summary.json"
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    episodes = read_jsonl(d / "episodes.jsonl")
    updates = read_jsonl(d / "updates.jsonl")
    evals = read_jsonl(d / "eval_summary.jsonl")
    algo = "double_dqn" if summary["cfg"]["agent"]["double_dqn"] else "dqn"
    seed = summary["cfg"]["train"]["seed"]
    final = summary.get("final_eval", {})
    periodic = [e for e in evals if e.get("kind") == "periodic"]
    best = max(periodic, key=lambda e: (e.get("max_x_pos", {}).get("mean", -1), e.get("agent_step", -1))) if periodic else None
    grads = [u["grad_norm_preclip"] for u in updates if "grad_norm_preclip" in u]
    clip = summary["cfg"]["agent"]["grad_clip"]
    train_last = episodes[-50:] if len(episodes) >= 50 else episodes
    return {
        "run_id": run_id,
        "algorithm": algo,
        "seed": seed,
        "summary": summary,
        "episodes": episodes,
        "updates": updates,
        "evals": evals,
        "periodic": periodic,
        "eval_steps": sorted({e["agent_step"] for e in periodic}),
        "final": final,
        "best_dev": best,
        "train_best_x": max((e["max_x_pos"] for e in episodes), default=0),
        "train_last50_x": float(np.mean([e["max_x_pos"] for e in train_last])) if train_last else 0.0,
        "train_clear_count": sum(1 for e in episodes if e["clear"]),
        "grad_clip": clip,
        "grad_clip_ratio": float(np.mean([g > clip for g in grads])) if grads else None,
        "grad_median": float(np.median(grads)) if grads else None,
        "grad_p90": float(np.percentile(grads, 90)) if grads else None,
        "wall_min": summary.get("wall_elapsed_s", 0) / 60,
        "agent_steps": summary.get("agent_steps", 0),
        "env_frames": summary.get("env_frames", 0),
        "updates_n": summary.get("updates", 0),
        "steps_per_s": summary.get("agent_steps_per_s", 0),
    }


def cp_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Clopper-Pearson exact interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def aggregate(runs: list[dict]) -> dict:
    out = {}
    for algo in ("double_dqn", "dqn"):
        rs = [r for r in runs if r["algorithm"] == algo]
        if not rs:
            continue
        steps = sorted({e["agent_step"] for r in rs for e in r["periodic"]})
        curve = {}
        for key, field in [("max_x", "max_x_pos"), ("return", "raw_return")]:
            means, stds = [], []
            for st in steps:
                vals = []
                for r in rs:
                    for e in r["periodic"]:
                        if e["agent_step"] == st:
                            vals.append(e[field]["mean"])
                means.append(float(np.mean(vals)) if vals else np.nan)
                stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            curve[key] = {"steps": steps, "mean": means, "std": stds, "n": len(rs)}
        finals_x = [r["main_eval"].get("max_x_pos", {}).get("mean", np.nan) for r in rs]
        finals_ret = [r["main_eval"].get("raw_return", {}).get("mean", np.nan) for r in rs]
        clears = [bool(r["main_eval"].get("clear_rate", 0.0) >= 1.0) for r in rs]
        k = int(sum(clears))
        lo, hi = cp_interval(k, len(rs))
        out[algo] = {
            "n_seeds": len(rs),
            "seeds": [r["seed"] for r in rs],
            "curve": curve,
            "final_max_x": {"values": finals_x, "mean": float(np.nanmean(finals_x)), "std": float(np.nanstd(finals_x, ddof=1)) if len(rs) > 1 else 0.0},
            "final_return": {"values": finals_ret, "mean": float(np.nanmean(finals_ret)), "std": float(np.nanstd(finals_ret, ddof=1)) if len(rs) > 1 else 0.0},
            "clear_count": k,
            "clear_rate": k / len(rs),
            "clear_ci95": [lo, hi],
            "best_dev_max_x": {"values": [r["best_dev"]["max_x_pos"]["mean"] if r["best_dev"] else np.nan for r in rs]},
        }
    return out


def plot_eval_curves(runs: list[dict], agg: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for algo in ("double_dqn", "dqn"):
        rs = [r for r in runs if r["algorithm"] == algo]
        for r in rs:
            xs = [e["agent_step"] for e in r["periodic"]]
            axes[0].plot(xs, [e["max_x_pos"]["mean"] for e in r["periodic"]], color=COLORS[algo], alpha=0.28, lw=1)
            axes[1].plot(xs, [e["raw_return"]["mean"] for e in r["periodic"]], color=COLORS[algo], alpha=0.28, lw=1)
        c = agg[algo]["curve"]
        for ax, key in [(axes[0], "max_x"), (axes[1], "return")]:
            m = np.array(c[key]["mean"], dtype=float)
            s = np.array(c[key]["std"], dtype=float)
            ax.plot(c[key]["steps"], m, color=COLORS[algo], lw=2.2, marker="o", ms=3, label=f"{LABELS[algo]} (mean±std, n={c[key]['n']})")
            ax.fill_between(c[key]["steps"], m - s, m + s, color=COLORS[algo], alpha=0.15)
    axes[0].set_xlabel("Agent decision step")
    axes[0].set_ylabel("Evaluation max x position")
    axes[0].set_title("Frozen greedy policy: progress")
    axes[1].set_xlabel("Agent decision step")
    axes[1].set_ylabel("Evaluation raw return")
    axes[1].set_title("Frozen greedy policy: return")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_eval_curves.png")
    plt.close(fig)


def plot_training_curves(runs: list[dict]) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    for ax, algo in zip(axes[:, 0], ("double_dqn", "dqn")):
        pass
    order = [("double_dqn", 0), ("double_dqn", 1), ("double_dqn", 2), ("dqn", 0), ("dqn", 1), ("dqn", 2)]
    for ax, (algo, seed) in zip(axes.flat, order):
        r = next((x for x in runs if x["algorithm"] == algo and x["seed"] == seed), None)
        if r is None:
            ax.set_visible(False)
            continue
        steps = np.array([e["agent_step_end"] for e in r["episodes"]], dtype=float)
        x = np.array([e["max_x_pos"] for e in r["episodes"]], dtype=float)
        w = min(50, max(1, len(x) // 10))
        ax.plot(steps, x, color=COLORS[algo], alpha=0.25, lw=0.8, label="raw")
        if len(x) > w:
            ax.plot(steps[w - 1 :], rolling(x, w), color=COLORS[algo], lw=1.8, label=f"rolling mean (w={w} episodes)")
        ax.set_title(f"{LABELS[algo]} seed {seed}", fontsize=10)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7)
    for ax in axes[-1, :]:
        ax.set_xlabel("Agent decision step")
    for ax in axes[:, 0]:
        ax.set_ylabel("Training episode max x")
    fig.tight_layout()
    fig.savefig(OUT / "fig_training_curves.png")
    plt.close(fig)


def plot_final_bars(runs: list[dict], agg: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, label in [(axes[0], "final_max_x", "Final max x position"), (axes[1], "final_return", "Final raw return")]:
        for i, algo in enumerate(("double_dqn", "dqn")):
            vals = agg[algo][key]["values"]
            ax.bar(i, agg[algo][key]["mean"], color=COLORS[algo], alpha=0.75, width=0.55)
            ax.scatter([i] * len(vals), vals, color="black", zorder=3, s=22)
            ax.errorbar(i, agg[algo][key]["mean"], yerr=agg[algo][key]["std"], color="black", capsize=4)
        ax.set_xticks([0, 1], [LABELS["double_dqn"], LABELS["dqn"]])
        ax.set_ylabel(label)
        ax.set_title(f"{label} (bars=mean, dots=seeds, n=3)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_final_comparison.png")
    plt.close(fig)


def plot_diagnostics(runs: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for r in runs:
        if not r["updates"]:
            continue
        u = r["updates"]
        x = [v["update"] for v in u]
        color = COLORS[r["algorithm"]]
        axes[0].plot(x, [v["loss"] for v in u], color=color, alpha=0.18, lw=0.6)
        axes[1].plot(x, [v["grad_norm_preclip"] for v in u], color=color, alpha=0.18, lw=0.6)
        w = min(100, max(1, len(u) // 10))
        if len(u) > w:
            axes[0].plot(x[w - 1 :], rolling(np.array([v["loss"] for v in u]), w), color=color, lw=1.6, label=f"{LABELS[r['algorithm']]} seed {r['seed']}")
            axes[1].plot(x[w - 1 :], rolling(np.array([v["grad_norm_preclip"] for v in u]), w), color=color, lw=1.6)
    axes[1].axhline(runs[0]["grad_clip"], color="black", ls="--", lw=1, label=f"clip={runs[0]['grad_clip']:g}")
    axes[0].set_xlabel("Optimizer update")
    axes[1].set_xlabel("Optimizer update")
    axes[0].set_ylabel("Huber loss")
    axes[1].set_ylabel("Gradient norm (pre-clip)")
    axes[0].set_title("Loss (raw thin, rolling w=100 thick)")
    axes[1].set_title("Gradient norm (raw thin, rolling w=100 thick)")
    axes[0].legend(fontsize=6, ncol=2)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_diagnostics.png")
    plt.close(fig)


def plot_action_distribution(runs: list[dict]) -> None:
    labels = ["NOOP", "right", "right+A", "right+B", "right+A+B", "A", "left"]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.36
    for i, algo in enumerate(("double_dqn", "dqn")):
        dists = []
        for r in runs:
            if r["algorithm"] != algo:
                continue
            for e in r["evals"]:
                if e.get("kind") == "final" and e.get("action_distribution"):
                    dists.append(e["action_distribution"])
        if not dists:
            continue
        m = np.mean(np.array(dists), axis=0)
        ax.bar(np.arange(7) + (i - 0.5) * width, m, width=width, color=COLORS[algo], label=f"{LABELS[algo]} (n={len(dists)})")
    ax.set_xticks(np.arange(7), labels, rotation=20)
    ax.set_ylabel("Action frequency")
    ax.set_title("Final greedy policy action distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "fig_action_distribution.png")
    plt.close(fig)


def write_macros(runs: list[dict], agg: dict) -> None:
    import subprocess

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        commit = "unknown"
    total_wall = sum(r["wall_min"] for r in runs) / 60
    completed = sum(1 for r in runs if r["agent_steps"] >= 1_000_000)
    total_dec = sum(r["agent_steps"] for r in runs)
    total_frames = sum(r["env_frames"] for r in runs)
    total_updates = sum(r["updates_n"] for r in runs)

    def fmt(x, nd=0):
        return f"{x:,.{nd}f}"

    d = agg["double_dqn"]
    q = agg["dqn"]
    d_clip = [r["grad_clip_ratio"] for r in runs if r["algorithm"] == "double_dqn" and r["grad_clip_ratio"] is not None]
    q_clip = [r["grad_clip_ratio"] for r in runs if r["algorithm"] == "dqn" and r["grad_clip_ratio"] is not None]
    best = max(runs, key=lambda r: (r["best_dev"]["max_x_pos"]["mean"] if r["best_dev"] else -1))
    best_dev = best["best_dev"] if best["best_dev"] else {}
    lines = [
        "% Auto-generated by scripts/analyze_results.py -- do not edit by hand.",
        f"\\newcommand{{\\CodeCommit}}{{{commit}}}",
        f"\\newcommand{{\\TotalWallH}}{{{total_wall:.1f}}}",
        f"\\newcommand{{\\TotalRunsCompleted}}{{{completed}}}",
        f"\\newcommand{{\\TotalDecisions}}{{{fmt(total_dec)}}}",
        f"\\newcommand{{\\TotalFrames}}{{{fmt(total_frames)}}}",
        f"\\newcommand{{\\TotalUpdates}}{{{fmt(total_updates)}}}",
        f"\\newcommand{{\\CommonStep}}{{{fmt(runs[0].get('main_step', 0))}}}",
        f"\\newcommand{{\\AllCompleted}}{{{completed}}}",
        f"\\newcommand{{\\DoubleFinalXMean}}{{{fmt(d['final_max_x']['mean'])}}}",
        f"\\newcommand{{\\DoubleFinalXStd}}{{{fmt(d['final_max_x']['std'])}}}",
        f"\\newcommand{{\\DQNFinalXMean}}{{{fmt(q['final_max_x']['mean'])}}}",
        f"\\newcommand{{\\DQNFinalXStd}}{{{fmt(q['final_max_x']['std'])}}}",
        f"\\newcommand{{\\DoubleFinalRMean}}{{{fmt(d['final_return']['mean'])}}}",
        f"\\newcommand{{\\DoubleFinalRStd}}{{{fmt(d['final_return']['std'])}}}",
        f"\\newcommand{{\\DQNFinalRMean}}{{{fmt(q['final_return']['mean'])}}}",
        f"\\newcommand{{\\DQNFinalRStd}}{{{fmt(q['final_return']['std'])}}}",
        f"\\newcommand{{\\DoubleClearCount}}{{{d['clear_count']}}}",
        f"\\newcommand{{\\DQNClearCount}}{{{q['clear_count']}}}",
        f"\\newcommand{{\\DoubleClearRate}}{{{d['clear_count']}/{d['n_seeds']}}}",
        f"\\newcommand{{\\DQNClearRate}}{{{q['clear_count']}/{q['n_seeds']}}}",
        f"\\newcommand{{\\DoubleCILow}}{{{d['clear_ci95'][0]*100:.0f}}}",
        f"\\newcommand{{\\DoubleCIHigh}}{{{d['clear_ci95'][1]*100:.0f}}}",
        f"\\newcommand{{\\DQNCILow}}{{{q['clear_ci95'][0]*100:.0f}}}",
        f"\\newcommand{{\\DQNCIHigh}}{{{q['clear_ci95'][1]*100:.0f}}}",
        f"\\newcommand{{\\BestDevAlgorithm}}{{{'Double DQN' if best['algorithm'] == 'double_dqn' else 'DQN'}}}",
        f"\\newcommand{{\\BestDevSeed}}{{{best['seed']}}}",
        f"\\newcommand{{\\BestDevStep}}{{{fmt(best_dev.get('agent_step', 0))}}}",
        f"\\newcommand{{\\BestDevX}}{{{fmt(best_dev.get('max_x_pos', {}).get('mean', 0))}}}",
        f"\\newcommand{{\\DoubleGradClipRatio}}{{{100*float(np.mean(d_clip)) if d_clip else 0:.1f}}}",
        f"\\newcommand{{\\DQNGradClipRatio}}{{{100*float(np.mean(q_clip)) if q_clip else 0:.1f}}}",
    ]
    (DATA / "macros.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows = []
    rows.append("% auto-generated best development checkpoint table")
    rows.append("\\begin{table}[htbp]\\centering\\small")
    rows.append("\\caption{开发评测选出的最佳检查点（补充展示，不是主比较）。}\\label{tab:best-dev}")
    rows.append("\\begin{tabular}{llrrrr}")
    rows.append("\\toprule")
    rows.append("算法 & seed & 检查点决策步 & 最远x & 原始回报 & 通关\\\\")
    rows.append("\\midrule")
    for r in runs:
        b = r["best_dev"]
        if not b:
            continue
        rows.append(
            f"{LABELS[r['algorithm']]} & {r['seed']} & {b['agent_step']:,} & "
            f"{b['max_x_pos']['mean']:.0f} & {b['raw_return']['mean']:.0f} & "
            f"{'是' if b.get('clear_rate', 0) >= 1.0 else '否'}\\\\"
        )
    rows.append("\\bottomrule\\end{tabular}\\end{table}")
    (DATA / "best_dev_table.tex").write_text("\n".join(rows), encoding="utf-8")


def tex_table(runs: list[dict], agg: dict) -> None:
    runs_lines = [
        "% auto-generated by scripts/analyze_results.py",
        "\\begin{table}[htbp]\\centering\\small",
        "\\caption{正式训练运行汇总（1,000,000 决策目标；主比较使用所有运行共同完成的最小检查点）。}\\label{tab:runs}",
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        "算法 & seed & 决策数 & 环境帧 & 更新数 & 最远x(训练) & 主比较步 & 主比较最远x & 1M最远x & 墙钟(min)\\\\",
        "\\midrule",
    ]
    for r in runs:
        final_1m = "--"
        if r["agent_steps"] >= 1_000_000:
            final_1m = f"{r['final'].get('max_x_pos', {}).get('mean', float('nan')):.0f}"
        runs_lines.append(
            f"{LABELS[r['algorithm']]} & {r['seed']} & {r['agent_steps']:,} & {r['env_frames']:,} & "
            f"{r['updates_n']:,} & {r['train_best_x']} & {r.get('main_step', 0):,} & "
            f"{r['main_eval'].get('max_x_pos', {}).get('mean', float('nan')):.0f} & {final_1m} & "
            f"{r['wall_min']:.1f}\\\\"
        )
    runs_lines += ["\\bottomrule\\end{tabular}\\end{table}"]

    fail_lines = [
        "% auto-generated by scripts/analyze_results.py",
        "\\begin{table}[htbp]\\centering\\small",
        "\\caption{主比较检查点的失败类型（每个 seed 1 个贪心回合）。}\\label{tab:failures}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "算法 & 通关 & 死亡 & 超时 & 未完成\\\\",
        "\\midrule",
    ]
    for algo in ("double_dqn", "dqn"):
        rs = [r for r in runs if r["algorithm"] == algo]
        counts = {"clear": 0, "death": 0, "timeout": 0, "incomplete": 0}
        for r in rs:
            for k in counts:
                counts[k] += int(r["final"].get("failures", {}).get(k, 0))
        fail_lines.append(
            f"{LABELS[algo]} & {counts['clear']} & {counts['death']} & "
            f"{counts['timeout']} & {counts['incomplete']}\\\\"
        )
    fail_lines += ["\\bottomrule\\end{tabular}\\end{table}"]

    agg_lines = [
        "% auto-generated by scripts/analyze_results.py",
        "\\begin{table}[htbp]\\centering\\small",
        "\\caption{主比较检查点的算法对比（贪心策略，$n=3$ 个训练 seed；区间为 Clopper--Pearson 95\\%）。}\\label{tab:aggregate}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "算法 & 最终最远x (mean$\\pm$std) & 最终回报 (mean$\\pm$std) & 通关数 & 通关率 95\\% CI\\\\",
        "\\midrule",
    ]
    for algo in ("double_dqn", "dqn"):
        a = agg.get(algo)
        if not a:
            continue
        ci = a["clear_ci95"]
        agg_lines.append(
            f"{LABELS[algo]} & {a['final_max_x']['mean']:.0f}$\\pm${a['final_max_x']['std']:.0f} & "
            f"{a['final_return']['mean']:.0f}$\\pm${a['final_return']['std']:.0f} & "
            f"{a['clear_count']}/{a['n_seeds']} & {a['clear_rate']*100:.0f}\\% [{ci[0]*100:.0f}, {ci[1]*100:.0f}]\\%\\\\"
        )
    agg_lines += ["\\bottomrule\\end{tabular}\\end{table}"]

    (DATA / "runs_table.tex").write_text("\n".join(runs_lines), encoding="utf-8")
    (DATA / "failures_table.tex").write_text("\n".join(fail_lines), encoding="utf-8")
    (DATA / "aggregate_table.tex").write_text("\n".join(agg_lines), encoding="utf-8")
    (DATA / "tables.tex").write_text(
        "\n\n".join(["\n".join(runs_lines), "\n".join(agg_lines), "\n".join(fail_lines)]),
        encoding="utf-8",
    )


def main() -> None:
    runs = [r for r in (load_run(rid) for rid in RUN_IDS) if r is not None]
    print("loaded runs:", [r["run_id"] for r in runs])
    if not runs:
        raise SystemExit("no completed runs found")
    common_step = min(max(r["eval_steps"]) for r in runs if r["eval_steps"])
    for r in runs:
        main_eval = next((e for e in r["periodic"] if e["agent_step"] == common_step), None)
        r["main_eval"] = main_eval if main_eval is not None else r["final"]
        r["main_step"] = common_step
    agg = aggregate(runs)
    plot_eval_curves(runs, agg)
    plot_training_curves(runs)
    plot_final_bars(runs, agg)
    plot_diagnostics(runs)
    plot_action_distribution(runs)
    tex_table(runs, agg)
    write_macros(runs, agg)
    out = {
        "runs": [
            {
                k: r[k]
                for k in [
                    "run_id", "algorithm", "seed", "agent_steps", "env_frames", "updates_n",
                    "wall_min", "steps_per_s", "train_best_x", "train_last50_x",
                    "train_clear_count", "grad_clip", "grad_clip_ratio", "grad_median", "grad_p90",
                ]
            }
            | {
                "final": r["final"],
            "main_eval": r.get("main_eval"),
                "best_dev_step": r["best_dev"]["agent_step"] if r["best_dev"] else None,
                "best_dev_max_x": r["best_dev"]["max_x_pos"]["mean"] if r["best_dev"] else None,
                "best_dev_return": r["best_dev"]["raw_return"]["mean"] if r["best_dev"] else None,
                "stop_reason": r["summary"].get("stop_reason"),
            }
            for r in runs
        ],
        "aggregate": agg,
        "common_step": common_step,
    }
    (ROOT / "results" / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("analysis written")


if __name__ == "__main__":
    main()
