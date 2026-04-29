# Reinforcement Learning for Text Flappy Bird

## General Overview

This project investigates the use of classical reinforcement learning methods in a compact control setting based on Text Flappy Bird. The environment retains the sequential decision-making structure of the original game while representing observations through low-dimensional distance features, making it suitable for tabular learning. The study analyzes how different update mechanisms affect learning dynamics, policy quality, and transfer across environment configurations.

## Technical Overview

The task is formulated as a tabular reinforcement learning problem with discrete states \(s = (dx, dy)\), where **dx** and **dy** describe the bird’s relative position to the next pipe gap. The agent chooses between two actions, **idle** and **flap**, and receives a reward of +1 for each time step survived. Two agents are implemented and compared: every-visit Monte Carlo control and Sarsa(λ) with accumulating eligibility traces. Both methods estimate \(Q(s,a)\) and derive policies using ε-greedy action selection.

## Key Techniques

- Tabular reinforcement learning
- Every-visit Monte Carlo control
- Sarsa(λ) with accumulating eligibility traces
- ε-greedy exploration
- State-value estimation with V(s) = max_a Q(s,a)
- Hyperparameter sensitivity analysis
- Generalization testing across environment layouts

## Results

Both reinforcement learning agents substantially outperform the random baseline and solve the training configuration after 4000 training episodes. In final evaluation, Monte Carlo and Sarsa(λ) both reach the capped mean return of **1000.00**, with a mean score of **99.00** passed pipes, while the random policy achieves only **11.45** mean return.

Monte Carlo shows faster early improvement, more stable learning behavior, and stronger robustness to ε values. Sarsa(λ) also learns an effective policy, but its training curve is noisier and its performance is more sensitive to λ. In transfer experiments, both agents suffer a clear performance drop on unseen layouts, although Sarsa(λ) shows slightly better generalization in some configurations.

### Visualizations

#### State-value maps

<table>
  <tr>
    <td align="center">
      <strong>Monte Carlo state-value map</strong>
    </td>
    <td align="center">
      <strong>Sarsa(λ) state-value map</strong>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/figures/mc_state_value_map.png" alt="Monte Carlo state-value map" width="420"/>
    </td>
    <td align="center">
      <img src="docs/figures/sarsa_state_value_map.png" alt="Sarsa lambda state-value map" width="420"/>
    </td>
  </tr>
</table>

#### Training dynamics and generalization

<table>
  <tr>
    <td align="center">
      <strong>Smoothed training curves</strong>
    </td>
    <td align="center">
      <strong>Generalization test</strong>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="docs/figures/smoothed_training_curves.png" alt="Smoothed training curves" width="420"/>
    </td>
    <td align="center">
      <img src="docs/figures/generalization_test.png" alt="Generalization test" width="420"/>
    </td>
  </tr>
</table>


## Report

More details are available in the project here:

[Full Report (PDF)](docs/Report.pdf)

## Repository Structure

```text
├── docs/ 
│   ├── figures/
│   └── Report.pdf
│
├── src/                            # Source code for agents and experiments
│   ├── __init__.py
│   ├── agents.py
│   ├── config.py
│   ├── env.py
│   ├── evaluation.py
│   ├── experiments.py
│   ├── plotting.py
│   └── policies.py
│
├── rl_text_flappy_bird.ipynb       # Main notebook for experiments
└── README.md
```

## Reproducibility / Notebooks

The main experiments and reported results are available in rl_text_flappy_bird.ipynb. Additional figures, including training curves, state-value maps, parameter sweeps, and generalization results, are stored in docs/figures/.