"""Experiment helpers for sensitivity and transfer studies."""

from __future__ import annotations

import pandas as pd

from .env import make_env
from .evaluation import greedy_policy, run_policy_episodes


def run_sweep(train_fn, base_config: dict, base_params: dict, param_name: str, values, seed: int = 0):
    rows = []

    for value in values:
        params = dict(base_params)
        params[param_name] = value
        env = make_env(**base_config)
        q_table, returns = train_fn(env, seed=seed, **params)
        policy = greedy_policy(q_table, env.action_space.n, seed=seed)
        results = run_policy_episodes(env, policy, episodes=40, seed=seed)
        rows.append(
            {
                param_name: value,
                "final_train_return": pd.Series(returns).tail(50).mean(),
                "eval_return": results["return"].mean(),
            }
        )

    return pd.DataFrame(rows)


def run_transfer_evaluation(
    transfer_configs: list[dict],
    mc_policy_fn,
    sarsa_policy_fn,
    episodes: int = 100,
    seed: int = 420,
):
    rows = []
    for cfg in transfer_configs:
        env = make_env(height=cfg["height"], width=cfg["width"], pipe_gap=cfg["pipe_gap"])
        mc_test = run_policy_episodes(env, mc_policy_fn, episodes=episodes, seed=seed)
        sarsa_test = run_policy_episodes(env, sarsa_policy_fn, episodes=episodes, seed=seed)

        rows.append(
            {
                "config": cfg["name"],
                "agent": "Monte Carlo",
                "mean_return": mc_test["return"].mean(),
                "mean_score": mc_test["score"].mean(),
            }
        )
        rows.append(
            {
                "config": cfg["name"],
                "agent": "Sarsa(lambda)",
                "mean_return": sarsa_test["return"].mean(),
                "mean_score": sarsa_test["score"].mean(),
            }
        )

    return pd.DataFrame(rows)
