"""Print a compact progress snapshot for the active formal run."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tail(path: Path) -> dict | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 65536))
        lines = [x for x in fh.read().decode("utf-8", errors="replace").splitlines() if x.strip()]
    for line in reversed(lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    return None


def main() -> None:
    runs = sorted(
        [p for p in (ROOT / "runs").glob("formal_*") if p.is_dir()],
        key=lambda p: p.stat().st_mtime,
    )
    active = None
    completed = []
    for d in runs:
        if (d / "run_summary.json").exists():
            s = json.loads((d / "run_summary.json").read_text(encoding="utf-8"))
            completed.append(
                {
                    "run_id": d.name,
                    "steps": s.get("agent_steps"),
                    "wall_min": round(s.get("wall_elapsed_s", 0) / 60, 1),
                    "final_x": s.get("final_eval", {}).get("max_x_pos", {}).get("mean"),
                    "clear": s.get("final_eval", {}).get("clear_rate"),
                    "stop": s.get("stop_reason"),
                }
            )
        else:
            active = d
    out = {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "completed": completed}
    if active is not None:
        last_u = tail(active / "updates.jsonl")
        last_e = tail(active / "eval_summary.jsonl")
        res = tail(active / "resources.jsonl")
        out["active_run"] = active.name
        out["agent_step"] = last_u.get("agent_step") if last_u else 0
        out["epsilon"] = last_u.get("epsilon") if last_u else None
        out["loss"] = last_u.get("loss") if last_u else None
        out["q_mean"] = last_u.get("q_mean") if last_u else None
        out["grad_norm"] = last_u.get("grad_norm_preclip") if last_u else None
        out["last_update_ts"] = last_u.get("ts") if last_u else None
        out["progress_pct"] = round(100 * out["agent_step"] / 1_000_000, 1)
        if last_e:
            out["last_eval"] = {
                "step": last_e.get("agent_step"),
                "max_x": last_e.get("max_x_pos", {}).get("mean"),
                "return": last_e.get("raw_return", {}).get("mean"),
                "death_rate": last_e.get("death_rate"),
                "timeout_rate": last_e.get("timeout_rate"),
            }
        if res:
            out["resource"] = {
                "proc_cpu_pct": res.get("proc_cpu_pct"),
                "proc_rss_gb": res.get("proc_rss_gb"),
                "gpu_util_pct": res.get("gpu_util_pct"),
                "gpu_temp_c": res.get("gpu_temp_c"),
                "torch_reserved_mb": res.get("torch_reserved_mb"),
            }
        out["episodes"] = sum(1 for _ in open(active / "episodes.jsonl", "rb")) if (active / "episodes.jsonl").exists() else 0
        if out["agent_step"]:
            elapsed = time.time() - active.stat().st_ctime
            out["avg_steps_per_s_since_start"] = round(out["agent_step"] / max(elapsed, 1), 1)
            out["eta_min"] = round((1_000_000 - out["agent_step"]) / max(out["agent_step"] / max(elapsed, 1), 1) / 60, 1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
