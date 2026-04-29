"""Tabular control agents: every-visit Monte Carlo and Sarsa(lambda)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .env import reset_env, step_env
from .policies import epsilon_greedy_action

State = tuple[int, int]


def train_every_visit_mc(
    env,
    episodes: int,
    gamma: float,
    epsilon: float,
    epsilon_decay: float,
    epsilon_min: float,
    max_steps: int,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    q_table = defaultdict(lambda: np.zeros(n_actions, dtype=float))
    counts = defaultdict(float)
    returns: list[float] = []

    for episode in range(episodes):
        state, _ = reset_env(env, seed=seed + episode)
        done = False
        steps = 0
        total_reward = 0.0
        episode_data: list[tuple[State, int, float]] = []

        while not done and steps < max_steps:
            action = epsilon_greedy_action(q_table, state, epsilon, n_actions, rng)
            next_state, reward, done, _ = step_env(env, action)
            episode_data.append((state, action, reward))
            state = next_state
            total_reward += reward
            steps += 1

        return_t = 0.0
        for state_t, action_t, reward_t in reversed(episode_data):
            return_t = reward_t + gamma * return_t
            key = (state_t, action_t)
            counts[key] += 1.0
            q_table[state_t][action_t] += (return_t - q_table[state_t][action_t]) / counts[key]

        returns.append(total_reward)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    return q_table, returns


def train_sarsa_lambda(
    env,
    episodes: int,
    alpha: float,
    gamma: float,
    epsilon: float,
    epsilon_decay: float,
    epsilon_min: float,
    lam: float,
    max_steps: int,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    q_table = defaultdict(lambda: np.zeros(n_actions, dtype=float))
    returns: list[float] = []

    for episode in range(episodes):
        traces = defaultdict(lambda: np.zeros(n_actions, dtype=float))
        state, _ = reset_env(env, seed=seed + episode)
        action = epsilon_greedy_action(q_table, state, epsilon, n_actions, rng)
        done = False
        steps = 0
        total_reward = 0.0

        while not done and steps < max_steps:
            next_state, reward, done, _ = step_env(env, action)
            total_reward += reward

            if done:
                td_target = reward
            else:
                next_action = epsilon_greedy_action(q_table, next_state, epsilon, n_actions, rng)
                td_target = reward + gamma * q_table[next_state][next_action]

            td_error = td_target - q_table[state][action]
            traces[state][action] += 1.0

            for traced_state in list(traces.keys()):
                q_table[traced_state] += alpha * td_error * traces[traced_state]
                traces[traced_state] *= gamma * lam

            state = next_state
            if not done:
                action = next_action
            steps += 1

        returns.append(total_reward)
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

    return q_table, returns
