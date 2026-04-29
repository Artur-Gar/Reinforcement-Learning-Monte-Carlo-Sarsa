"""Default experiment configuration used in the assignment."""

SEED = 40
BASE_CONFIG = {"height": 15, "width": 20, "pipe_gap": 4}

MC_PARAMS = {
    "episodes": 4000,
    "gamma": 0.99,
    "epsilon": 0.15,
    "epsilon_decay": 0.999,
    "epsilon_min": 0.02,
    "max_steps": 1200,
}

SARSA_PARAMS = {
    "episodes": 4000,
    "alpha": 0.1,
    "gamma": 0.99,
    "epsilon": 0.15,
    "epsilon_decay": 0.999,
    "epsilon_min": 0.02,
    "lam": 0.9,
    "max_steps": 1200,
}

EVAL_EPISODES = 100
