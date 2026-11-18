"""Gymnasium / gym-super-mario-bros environment construction."""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import gym_super_mario_bros  # noqa: F401  (registers the environments)
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY, SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

ACTION_SETS = {
    "RIGHT_ONLY": RIGHT_ONLY,
    "SIMPLE_MOVEMENT": SIMPLE_MOVEMENT,
    "COMPLEX_MOVEMENT": COMPLEX_MOVEMENT,
}


def make_env(
    env_id: str = "SuperMarioBros-1-1-v0",
    action_set: str = "SIMPLE_MOVEMENT",
    render_mode: str | None = None,
) -> gym.Env:
    """Create the wrapped environment.

    ``JoypadSpace`` turns the NES 8-button bitmask (Discrete(256)) into the
    compact action set, e.g. 7 actions for SIMPLE_MOVEMENT.  The environment is
    deterministic given the same starting state and action sequence; ``seed``
    on reset only seeds the Gymnasium RNG because the NES backup state is
    restored bit-for-bit.
    """
    if action_set not in ACTION_SETS:
        raise ValueError(f"unknown action_set {action_set!r}; choose from {list(ACTION_SETS)}")
    env = gym.make(env_id, render_mode=render_mode)
    env = JoypadSpace(env, ACTION_SETS[action_set])
    return env


def action_meanings(env: gym.Env) -> list[str]:
    """Return human-readable meanings in the order of the discrete action ids."""
    return list(env.get_action_meanings())


def env_metadata(env: gym.Env) -> dict[str, Any]:
    """Small metadata dict written into the run directory."""
    return dict(
        env_id=env.spec.id if env.spec is not None else None,
        action_meanings=action_meanings(env),
        n_actions=env.action_space.n,
        observation_space=str(env.observation_space),
        seeded_reset_note=(
            "gym-super-mario-bros restores a backup NES state on reset; the seed "
            "does not alter the initial game state. Episodes with the same "
            "policy therefore share the same start state."
        ),
    )
