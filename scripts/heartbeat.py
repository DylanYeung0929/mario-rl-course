"""Write a lightweight progress snapshot for the currently running experiment.

Only small summaries are tracked in Git; full JSONL logs and weights stay in
``runs/`` (ignored by Git).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tail_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 65536))
        lines = [ln for ln in fh.read().decode("utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines:
        return None
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError:
        return None


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "rb") as fh:
        return sum(1 for _ in fh)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--status", default="running")
    ap.add_argument("--algorithm", default="")
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--elapsed-min", type=float, default=None)
    args = ap.parse_args()

    run_dir = ROOT / "runs" / args.run_id
    progress = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_id": args.run_id,
        "status": args.status,
        "algorithm": args.algorithm,
        "seed": args.seed,
        "elapsed_min": args.elapsed_min,
        "episodes": count_lines(run_dir / "episodes.jsonl"),
        "updates_logged": count_lines(run_dir / "updates.jsonl"),
        "last_episode": tail_json(run_dir / "episodes.jsonl"),
        "last_update": tail_json(run_dir / "updates.jsonl"),
        "latest_resource": tail_json(run_dir / "resources.jsonl"),
        "run_dir": str(run_dir),
    }
    last_update = progress["last_update"] or {}
    progress["agent_step"] = last_update.get("agent_step")
    progress["env_frames"] = last_update.get("env_frames")
    progress["optimizer_update"] = last_update.get("update")

    out = ROOT / "results" / "progress.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(progress, fh, ensure_ascii=False, indent=2)
    print(json.dumps(progress, ensure_ascii=False))


if __name__ == "__main__":
    main()
