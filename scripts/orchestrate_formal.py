"""Run the six formal experiments sequentially with heartbeats and Git pushes.

Plan (paired by seed, so neither algorithm gets more budget first):
    double_dqn seed 0, dqn seed 0, double_dqn seed 1, dqn seed 1,
    double_dqn seed 2, dqn seed 2.

Each run: 1,000,000 agent decisions, eval + checkpoint every 100k, per-run
wall-clock cap 120 min (inside train.py).  A failed run is retried once; if it
still fails the failure is recorded and the remaining runs continue, so the
final table can disclose what is missing instead of hiding it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
RESULTS = ROOT / "results"
LOGS = ROOT / "runs" / "orchestrator_logs"
HEARTBEAT_EVERY_S = 1800
ENV = {
    **os.environ,
    "PYTHONPATH": str(ROOT / "src"),
    "GIT_TERMINAL_PROMPT": "0",
}


def run_cmd(cmd: list[str], cwd: Path = ROOT, timeout: int | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=cwd,
        env=ENV,
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=0x08000000 if os.name == "nt" else 0,
    )


def git_commit_push(message: str) -> dict:
    """Commit lightweight result files and push. Never forces."""
    run_cmd(["git", "add", "results"])
    staged = run_cmd(["git", "diff", "--cached", "--quiet"])
    if staged.returncode == 0:
        return {"committed": False, "pushed": False, "reason": "no staged changes"}
    commit = run_cmd(["git", "commit", "-m", message])
    if commit.returncode != 0:
        return {"committed": False, "pushed": False, "error": commit.stderr[-1000:]}
    push = run_cmd(["git", "push"])
    return {
        "committed": True,
        "pushed": push.returncode == 0,
        "push_error": None if push.returncode == 0 else push.stderr[-1000:],
    }


def heartbeat(run_id: str, algo: str, seed: int, status: str, t0: float) -> None:
    elapsed = round((time.time() - t0) / 60, 1)
    run_cmd(
        [
            str(PY),
            "scripts/heartbeat.py",
            "--run-id",
            run_id,
            "--status",
            status,
            "--algorithm",
            algo,
            "--seed",
            str(seed),
            "--elapsed-min",
            str(elapsed),
        ]
    )


def read_json(path: Path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def run_one(seed: int, algo: str) -> dict:
    run_id = f"formal_{algo}_seed{seed}"
    cmd = [
        str(PY),
        "-m",
        "mario_rl.train",
        "--config",
        "configs/formal.yaml",
        "--run-id",
        run_id,
        "--seed",
        str(seed),
    ]
    if algo == "dqn":
        cmd.append("--no-double-dqn")

    LOGS.mkdir(parents=True, exist_ok=True)
    console = LOGS / f"{run_id}.console.log"
    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.time()
    attempt = 0
    record = {
        "run_id": run_id,
        "algorithm": algo,
        "seed": seed,
        "started_at": started,
        "command": " ".join(cmd),
        "attempts": 0,
    }

    while attempt < 2:
        attempt += 1
        record["attempts"] = attempt
        with open(console, "a", encoding="utf-8") as log:
            log.write(f"\n===== attempt {attempt} {datetime.now().isoformat()} =====\n")
            log.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=ENV,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=0x08000000 if os.name == "nt" else 0,
            )
            next_hb = time.time() + HEARTBEAT_EVERY_S
            hard_deadline = time.time() + 150 * 60
            while proc.poll() is None:
                time.sleep(30)
                if time.time() > hard_deadline:
                    proc.kill()
                    proc.wait(timeout=30)
                    record[f"timeout_attempt_{attempt}"] = "killed after 150 min hard cap"
                    break
                if time.time() >= next_hb:
                    heartbeat(run_id, algo, seed, "running", t0)
                    commit = git_commit_push(
                        f"Heartbeat {run_id}: {round((time.time()-t0)/60,1)} min"
                    )
                    with open(RESULTS / "push_log.jsonl", "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"ts": datetime.now().isoformat(), "run_id": run_id, **commit}) + "\n")
                    next_hb = time.time() + HEARTBEAT_EVERY_S
            record["exit_code"] = proc.returncode
        if proc.returncode == 0:
            break
        record[f"error_attempt_{attempt}"] = f"exit code {proc.returncode}; see {console}"
        # Limited recovery: resume from the auto-saved final checkpoint if one
        # exists.  Replay buffer is not restored, so this is not bit-exact
        # continuation (documented in README).
        final_ckpt = ROOT / "runs" / run_id / "checkpoints" / "final.pt"
        if final_ckpt.exists() and "--resume" not in cmd:
            cmd.extend(["--resume", str(final_ckpt)])
            record["resume_attempt_2_from"] = str(final_ckpt)
        time.sleep(5)

    heartbeat(run_id, algo, seed, "finished" if record.get("exit_code") == 0 else "failed", t0)
    record["finished_at"] = datetime.now().isoformat(timespec="seconds")
    record["wall_min"] = round((time.time() - t0) / 60, 2)
    record["console_log"] = str(console)

    run_dir = ROOT / "runs" / run_id
    summary = read_json(run_dir / "run_summary.json")
    if summary:
        record.update(
            {
                "stop_reason": summary.get("stop_reason"),
                "agent_steps": summary.get("agent_steps"),
                "env_frames": summary.get("env_frames"),
                "updates": summary.get("updates"),
                "episodes": summary.get("episodes"),
                "agent_steps_per_s": summary.get("agent_steps_per_s"),
                "final_eval": summary.get("final_eval"),
                "final_checkpoint_sha256": summary.get("final_checkpoint_sha256"),
            }
        )
    identity = read_json(run_dir / "run_identity.json", {})
    record["config_sha256"] = identity.get("config_sha256")
    record["git_commit"] = read_json(run_dir / "git_identity.json", {}).get("commit")

    # Copy only small records into tracked results/ (full logs stay in runs/).
    dest = RESULTS / run_id
    dest.mkdir(parents=True, exist_ok=True)
    for name in ["run_summary.json", "final_eval.json", "config.yaml", "run_identity.json", "git_identity.json"]:
        src = run_dir / name
        if src.exists():
            (dest / name).write_bytes(src.read_bytes())
    with open(RESULTS / "index.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    index = [json.loads(line) for line in (RESULTS / "index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    (RESULTS / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    commit = git_commit_push(
        f"Formal run {run_id}: {record.get('agent_steps')} decisions, "
        f"{record.get('stop_reason')}, {record.get('wall_min')} min"
    )
    with open(RESULTS / "push_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": datetime.now().isoformat(), "run_id": run_id, **commit}) + "\n")
    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    plan = [(seed, algo) for seed in (0, 1, 2) for algo in ("double_dqn", "dqn")]
    print("formal plan:", plan, flush=True)
    if args.dry_run:
        return
    all_records = []
    t_all = time.time()
    for seed, algo in plan:
        rec = run_one(seed, algo)
        all_records.append(rec)
        print(json.dumps(rec, ensure_ascii=False, default=str), flush=True)
    total = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "total_wall_min": round((time.time() - t_all) / 60, 1),
        "runs": all_records,
    }
    (RESULTS / "formal_total.json").write_text(
        json.dumps(total, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    commit = git_commit_push(
        f"Formal comparison complete: {len([r for r in all_records if r.get('exit_code')==0])}/6 runs"
    )
    with open(RESULTS / "push_log.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": datetime.now().isoformat(), "run_id": "ALL", **commit}) + "\n")
    print(json.dumps(total, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
