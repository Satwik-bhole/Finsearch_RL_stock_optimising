# DQN on the Inverted Pendulum (Pendulum-v1)

FinSearch mid-term assignment: **deep reinforcement learning for optimising
trading strategies** — theory of the DQN algorithm, plus a working solution of
the classic inverted pendulum swing-up problem using **DQN instead of DDPG**
(the continuous torque is discretised into 15 levels so a value-based method
can be used).

## Contents

| File | Purpose |
|---|---|
| `dqn_pendulum.py` | Complete DQN implementation (PyTorch + Gymnasium): Q-network, replay buffer, ε-greedy exploration, soft target updates, training / evaluation / plotting |
| `report.tex` | LaTeX report: MDPs, Q-learning, DQN theory, advantages & limitations, DQN vs DDPG, the pendulum problem, code walk-through, results |
| `results/` | Created after training: model weights (`dqn_pendulum.pt`), per-episode returns (`rewards.csv`), training curve (`training_curve.png`) |
| `requirements.txt` | Python dependencies |

## Setup

Requires **Python 3.10+**.

```bash
# 1. (Recommended) create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt
```

The code runs fine on CPU (a full training run takes a few minutes); it will
automatically use a CUDA GPU if one is available.

## Running

### Train

```bash
python dqn_pendulum.py
```

Trains for 300 episodes (~60,000 steps), printing progress every 10 episodes:

```
episode   10 | return  -1387.4 | avg(20)  -1298.5 | eps 0.836
...
episode  300 | return   -128.3 | avg(20)   -186.9 | eps 0.050
```

On completion it saves into `results/`:

- `dqn_pendulum.pt` — trained Q-network weights
- `rewards.csv` — return of every episode
- `training_curve.png` — reward curve (used as the figure in the report)

Options: `--episodes N` (training length), `--seed N` (reproducibility).

### Evaluate the trained agent

```bash
python dqn_pendulum.py --eval            # greedy policy, prints average return
python dqn_pendulum.py --eval --render   # ... with an animation window
```

`--render` opens a window showing the pendulum swinging up and balancing;
it needs the optional `pygame` package: `pip install pygame`.

A trained agent scores roughly **-150 to -250** on average (near 0 when the
episode happens to start upright); an untrained/random agent scores about
**-1200**.

## Building the report

Compile `report.tex` with any standard LaTeX distribution, e.g.

```bash
pdflatex report.tex
pdflatex report.tex   # second pass resolves the table of contents / references
```

or simply upload `report.tex` together with the `results/` folder to
[Overleaf](https://www.overleaf.com). **Train first** — the report includes
`results/training_curve.png` as a figure.

## How it works (short version)

- `Pendulum-v1`: state `[cos θ, sin θ, θ̇]`, continuous torque in `[-2, 2]`,
  reward `-(θ² + 0.1·θ̇² + 0.001·u²)`, 200-step episodes. The torque is too
  weak to lift the pendulum directly — the agent must learn to swing back and
  forth to build energy, then catch and balance the pendulum upright.
- **Discretisation**: DQN needs a finite action set (it takes a max over
  actions), so `[-2, 2]` is replaced by 15 evenly spaced torques — this is the
  step that lets DQN substitute for DDPG on a continuous-control task.
- **DQN**: an MLP (3 → 128 → 128 → 15) predicts one Q-value per torque.
  It is trained to satisfy the Bellman equation, using a **replay buffer**
  (breaks sample correlation) and a slowly-tracking **target network**
  (stabilises the bootstrap target), with ε-greedy exploration decaying
  from 1.0 to 0.05.

Full details, derivations, and the line-by-line code explanation are in
`report.tex`.
