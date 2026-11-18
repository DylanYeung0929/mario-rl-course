"""Configuration objects and YAML loading for the Mario RL project.

The configuration is intentionally explicit: every experiment is defined by a
YAML file plus a few command-line overrides, and the resolved configuration is
written into the run directory so that a run can always be reproduced.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class EnvConfig:
    env_id: str = "SuperMarioBros-1-1-v0"
    action_set: str = "SIMPLE_MOVEMENT"   # SIMPLE_MOVEMENT / COMPLEX_MOVEMENT / RIGHT_ONLY
    frame_skip: int = 4                   # 底层模拟帧数 / 一次智能体决策
    max_episode_decisions: int = 3000     # 智能体决策步上限（截断）
    render_mode: str | None = None        # 训练时 None；评测/录像时 rgb_array


@dataclass
class PreprocessConfig:
    gray_size: int = 84                   # 灰度缩放后的边长
    stack: int = 4                        # 帧堆叠数量


@dataclass
class AgentConfig:
    gamma: float = 0.99
    lr: float = 1.0e-4
    batch_size: int = 32
    replay_size: int = 50_000             # uint8 存储，容量说明见 replay.py
    warmup_agent_steps: int = 20_000
    train_every: int = 4                  # 每 N 个智能体决策做一次梯度更新
    target_sync_updates: int = 1_000      # 每 N 次优化器更新同步目标网络
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_agent_steps: int = 100_000
    double_dqn: bool = True
    huber_delta: float = 1.0
    grad_clip: float = 10.0
    eval_epsilon: float = 0.0             # 主评测使用贪心策略
    optimizer: str = "adam"
    device: str = "cuda"                  # cuda / cpu


@dataclass
class TrainConfig:
    seed: int = 0
    total_agent_steps: int = 200_000
    eval_every_agent_steps: int = 50_000
    eval_episodes: int = 3
    eval_seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    checkpoint_every_agent_steps: int = 50_000
    log_update_every: int = 100           # 每 N 次更新记录一行
    max_wall_clock_min: float = 0.0       # 0 表示不限制；>0 时到点停止
    out_root: str = "runs"


@dataclass
class Config:
    env: EnvConfig = field(default_factory=EnvConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _from_dict(cls, data: dict[str, Any] | None):
    """Instantiate a dataclass from a dict, rejecting unknown keys."""
    if data is None:
        return cls()
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path) -> Config:
    """Load a YAML config file into a :class:`Config`."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config(
        env=_from_dict(EnvConfig, raw.get("env")),
        preprocess=_from_dict(PreprocessConfig, raw.get("preprocess")),
        agent=_from_dict(AgentConfig, raw.get("agent")),
        train=_from_dict(TrainConfig, raw.get("train")),
    )


def save_config(cfg: Config, path: str | Path) -> None:
    """Write the resolved config as YAML (human-readable record)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, allow_unicode=True, sort_keys=False)
