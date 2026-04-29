"""Plotting utilities for assignment visuals."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .env import all_states


def plot_training_curve(returns, title: str):
    curve = pd.Series(returns, dtype=float)
    plt.figure(figsize=(10, 4))
    plt.plot(curve.values, alpha=0.3, label="episode return")
    plt.title(title)
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.legend()
    plt.show()


def plot_value_map(q_table, env, name: str):
    rows = []
    for dx, dy in all_states(env):
        q_values = q_table[(dx, dy)] if (dx, dy) in q_table else np.zeros(env.action_space.n, dtype=float)
        rows.append({"dx": dx, "dy": dy, "value": q_values.max()})

    frame = pd.DataFrame(rows)
    value_grid = frame.pivot(index="dy", columns="dx", values="value").sort_index()

    plt.figure(figsize=(6, 4))
    plt.imshow(value_grid.values, origin="lower", aspect="auto")
    plt.title(f"{name} - V(s) = max_a Q(s,a)")
    plt.xlabel("dx")
    plt.ylabel("dy")
    plt.colorbar()
    plt.show()
