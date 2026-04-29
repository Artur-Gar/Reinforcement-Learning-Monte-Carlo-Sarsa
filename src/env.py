"""Environment wrappers for Gymnasium TextFlappyBird."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import text_flappy_bird_gym  # noqa: F401  # Registers TextFlappyBird env IDs.

State = tuple[int, int]


def make_env(**kwargs: Any):
    return gym.make("TextFlappyBird-v0", **kwargs)


def reset_env(env, seed: int | None = None) -> tuple[State, dict[str, Any]]:
    obs, info = env.reset(seed=seed)
    return tuple(obs), info


def step_env(env, action: int) -> tuple[State, float, bool, dict[str, Any]]:
    obs, reward, terminated, truncated, info = env.step(action)
    return tuple(obs), float(reward), bool(terminated or truncated), info


def all_states(env) -> list[State]:
    x_space, y_space = env.observation_space.spaces
    x_start = getattr(x_space, "start", 0)
    y_start = getattr(y_space, "start", 0)
    return [
        (dx, dy)
        for dx in range(x_start, x_start + x_space.n)
        for dy in range(y_start, y_start + y_space.n)
    ]
