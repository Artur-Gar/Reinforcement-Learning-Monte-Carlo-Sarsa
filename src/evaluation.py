"""Evaluation helpers for Text Flappy Bird policies."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .env import reset_env, step_env
from .policies import greedy_policy, random_policy


def run_policy_episodes(env, policy_fn, episodes: int = 40, max_steps: int = 1000, seed: int = 0):
    rows = []

    for episode in range(episodes):
        state, info = reset_env(env, seed=seed + episode)
        done = False
        total_reward = 0.0
        steps = 0
        final_info = info

        while not done and steps < max_steps:
            action = policy_fn(state)
            state, reward, done, final_info = step_env(env, action)
            total_reward += reward
            steps += 1

        rows.append(
            {
                "episode": episode + 1,
                "return": total_reward,
                "score": final_info.get("score", np.nan),
                "steps": steps,
            }
        )

    return pd.DataFrame(rows)


def summary_table(results: pd.DataFrame, name: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "agent": [name],
            "mean_return": [results["return"].mean()],
            "std_return": [results["return"].std(ddof=0)],
            "mean_score": [results["score"].mean()],
            "max_return": [results["return"].max()],
        }
    )


__all__ = ["greedy_policy", "random_policy", "run_policy_episodes", "summary_table"]
