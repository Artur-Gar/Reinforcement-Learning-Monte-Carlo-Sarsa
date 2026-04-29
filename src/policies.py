"""Policy helpers shared by control algorithms and evaluation."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

State = tuple[int, int]


def argmax_random_tie(q_values: np.ndarray, rng: np.random.Generator) -> int:
    top = float("-inf")
    ties: list[int] = []

    for action, value in enumerate(q_values):
        if value > top:
            top = value
            ties = [action]
        elif value == top:
            ties.append(action)

    return int(rng.choice(ties))


def epsilon_greedy_action(
    q_table: Mapping[State, np.ndarray],
    state: State,
    epsilon: float,
    n_actions: int,
    rng: np.random.Generator,
) -> int:
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    return argmax_random_tie(q_table[state], rng)


def greedy_policy(
    q_table: Mapping[State, np.ndarray],
    n_actions: int,
    seed: int | None = None,
) -> Callable[[State], int]:
    rng = np.random.default_rng(seed)

    def policy(state: State) -> int:
        q_values = q_table[state] if state in q_table else np.zeros(n_actions, dtype=float)
        return argmax_random_tie(q_values, rng)

    return policy


def random_policy(env, seed: int | None = None) -> Callable[[State], int]:
    rng = np.random.default_rng(seed)

    def policy(_state: State) -> int:
        return int(rng.integers(env.action_space.n))

    return policy
