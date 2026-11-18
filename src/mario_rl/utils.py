"""Run bookkeeping: logging, resource sampling, checkpoints and hashes."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def json_default(obj: Any):
    """Convert NumPy scalars/arrays so every log stays valid JSON."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class JsonlWriter:
    """Append-only JSON Lines writer that flushes every record."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False, default=json_default) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def setup_logging(log_path: str | Path) -> None:
    """Tee stdout/stderr into a run-local log file."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    class Tee:
        def __init__(self, *streams):
            self.streams = streams

        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()

        def flush(self):
            for s in self.streams:
                s.flush()

    fh = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = Tee(sys.__stdout__, fh)
    sys.stderr = Tee(sys.__stderr__, fh)


def capture_rng_state() -> dict[str, Any]:
    """Capture RNG states using only primitives/tensors.

    Checkpoints are therefore loadable with ``torch.load(..., weights_only=True)``
    (no arbitrary pickle execution).
    """
    py_state = random.getstate()
    np_state = np.random.get_state()
    state = {
        "python": {
            "version": py_state[0],
            "keys": list(py_state[1]),
            "gauss": py_state[2],
        },
        "numpy": {
            "name": str(np_state[0]),
            "keys": torch.as_tensor(np.asarray(np_state[1], dtype=np.uint32).copy()),
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch": torch.get_rng_state().clone(),
    }
    if torch.cuda.is_available():
        state["cuda"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    py = state["python"]
    random.setstate((py["version"], tuple(py["keys"]), py["gauss"]))
    np_state = state["numpy"]
    keys = np_state["keys"]
    if isinstance(keys, torch.Tensor):
        keys = keys.cpu().numpy().astype(np.uint32)
    np.random.set_state(
        (
            np_state["name"],
            np.asarray(keys, dtype=np.uint32),
            int(np_state["pos"]),
            int(np_state["has_gauss"]),
            float(np_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    path: str | Path,
    agent,
    train_state: dict[str, Any],
    config_dict: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> str:
    """Atomically write a checkpoint.  Returns the SHA256 of the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "created_at": now_iso(),
        "agent": agent.state_dict(),
        "train_state": train_state,
        "config": config_dict,
        "rng": capture_rng_state(),
        "torch_version": str(torch.__version__),
        "cuda_available": torch.cuda.is_available(),
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return sha256_file(path)


def load_checkpoint(path: str | Path, agent, restore_rng: bool = True) -> dict[str, Any]:
    # Checkpoints are produced by this project and contain only tensors and
    # primitives, so weights_only=True prevents arbitrary code execution.
    payload = torch.load(path, map_location=agent.device, weights_only=True)
    agent.load_state_dict(payload["agent"])
    if restore_rng and "rng" in payload:
        restore_rng_state(payload["rng"])
    return payload


class ResourceMonitor(threading.Thread):
    """Sample CPU/RAM/GPU every ``interval`` seconds into a JSONL file."""

    def __init__(self, path: str | Path, interval: float = 10.0, device: torch.device | None = None):
        super().__init__(daemon=True)
        self.path = Path(path)
        self.interval = float(interval)
        self.device = device
        self._stop = threading.Event()
        self._process = psutil.Process(os.getpid())
        self._writer: JsonlWriter | None = None
        self._t0 = time.time()

    def _gpu_sample(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if torch.cuda.is_available():
            out["torch_allocated_mb"] = torch.cuda.memory_allocated() / 2**20
            out["torch_reserved_mb"] = torch.cuda.memory_reserved() / 2**20
            out["torch_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=CREATE_NO_WINDOW,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                vals = [v.strip() for v in proc.stdout.strip().splitlines()[0].split(",")]
                out.update(
                    gpu_util_pct=float(vals[0]),
                    gpu_mem_used_mb=float(vals[1]),
                    gpu_mem_total_mb=float(vals[2]),
                    gpu_temp_c=float(vals[3]),
                    gpu_power_w=float(vals[4]),
                )
        except Exception as exc:  # missing nvidia-smi is recorded, not fatal
            out["gpu_error"] = str(exc)
        return out

    def run(self) -> None:
        self._writer = JsonlWriter(self.path)
        self._process.cpu_percent(None)
        while not self._stop.wait(self.interval):
            mem = psutil.virtual_memory()
            rec = {
                "ts": now_iso(),
                "wall_s": round(time.time() - self._t0, 1),
                "cpu_pct": psutil.cpu_percent(None),
                "proc_cpu_pct": self._process.cpu_percent(None),
                "ram_used_gb": round(mem.used / 2**30, 2),
                "ram_total_gb": round(mem.total / 2**30, 2),
                "proc_rss_gb": round(self._process.memory_info().rss / 2**30, 2),
            }
            rec.update(self._gpu_sample())
            self._writer.write(rec)
        self._writer.close()

    def stop(self) -> None:
        self._stop.set()
        self.join(timeout=10)
