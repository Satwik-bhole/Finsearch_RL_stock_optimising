"""
Deep Q-Network (DQN) on the inverted pendulum (Gymnasium `Pendulum-v1`).

Pendulum-v1 has a *continuous* action space (torque in [-2, 2]), which is why
it is usually solved with actor-critic methods such as DDPG. DQN, however,
can only handle a *finite* set of actions, because it needs the max over
actions of Q(s, a) both to act greedily and to build its bootstrap target.
The trick used here is to discretise the torque range into N_ACTIONS evenly
spaced values, turning the continuous control problem into a discrete one
that vanilla DQN can solve.

Usage:
    python dqn_pendulum.py                 # train (saves model + plot in results/)
    python dqn_pendulum.py --episodes 500  # train longer
    python dqn_pendulum.py --eval          # greedy evaluation of the saved model
    python dqn_pendulum.py --eval --render # ... with an animation window (needs pygame)
"""

import argparse
import csv
import math
import random
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

# ----------------------------- hyperparameters ------------------------------
ENV_ID = "Pendulum-v1"
N_ACTIONS = 15          # discretisation of the torque range [-2, 2]
GAMMA = 0.99            # discount factor
LR = 1e-3               # Adam learning rate
BATCH_SIZE = 128
BUFFER_CAPACITY = 100_000
WARMUP_STEPS = 1_000    # steps of pure random exploration before learning starts
EPS_START = 1.0         # epsilon-greedy schedule
EPS_END = 0.05
EPS_DECAY = 10_000      # decay time-constant (in environment steps)
TAU = 0.005             # soft target-network update coefficient
GRAD_CLIP = 10.0        # gradient-norm clipping
RESULTS_DIR = Path(__file__).parent / "results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------- Q-network ----------------------------------
class QNetwork(nn.Module):
    """MLP that maps a state to one Q-value per discrete action.

    Pendulum's observation is [cos(theta), sin(theta), theta_dot] (3 numbers),
    so the network is tiny: 3 -> 128 -> 128 -> N_ACTIONS.
    """

    def __init__(self, state_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


# ------------------------------ replay buffer -------------------------------
class ReplayBuffer:
    """Fixed-size FIFO store of (s, a, r, s', done) transitions.

    Sampling uniformly at random breaks the temporal correlation between
    consecutive transitions, which is one of the two key stabilising ideas
    of DQN (the other being the target network).
    """

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.as_tensor(np.array(states), dtype=torch.float32, device=DEVICE),
            torch.as_tensor(actions, dtype=torch.int64, device=DEVICE).unsqueeze(1),
            torch.as_tensor(rewards, dtype=torch.float32, device=DEVICE).unsqueeze(1),
            torch.as_tensor(np.array(next_states), dtype=torch.float32, device=DEVICE),
            torch.as_tensor(dones, dtype=torch.float32, device=DEVICE).unsqueeze(1),
        )

    def __len__(self):
        return len(self.buffer)


# -------------------------------- DQN agent ---------------------------------
class DQNAgent:
    def __init__(self, state_dim: int, n_actions: int):
        self.n_actions = n_actions
        self.policy_net = QNetwork(state_dim, n_actions).to(DEVICE)
        self.target_net = QNetwork(state_dim, n_actions).to(DEVICE)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=LR)
        self.buffer = ReplayBuffer(BUFFER_CAPACITY)
        self.steps_done = 0

    def epsilon(self) -> float:
        """Exponentially decayed exploration rate."""
        return EPS_END + (EPS_START - EPS_END) * math.exp(-self.steps_done / EPS_DECAY)

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        """Epsilon-greedy action selection (pure greedy when evaluating)."""
        if not greedy and random.random() < self.epsilon():
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.as_tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            return int(self.policy_net(s).argmax(dim=1).item())

    def learn(self):
        """One gradient step on a minibatch sampled from the replay buffer."""
        if len(self.buffer) < max(BATCH_SIZE, WARMUP_STEPS):
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(BATCH_SIZE)

        # Q(s, a) for the actions that were actually taken
        q_values = self.policy_net(states).gather(1, actions)

        # Bootstrap target r + gamma * max_a' Q_target(s', a'), computed with
        # the frozen target network so the regression target does not chase
        # its own updates.
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1, keepdim=True).values
            targets = rewards + GAMMA * (1.0 - dones) * next_q

        loss = nn.functional.smooth_l1_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), GRAD_CLIP)
        self.optimizer.step()

        # Polyak (soft) update: target <- tau * policy + (1 - tau) * target
        with torch.no_grad():
            for tp, pp in zip(self.target_net.parameters(), self.policy_net.parameters()):
                tp.mul_(1.0 - TAU).add_(TAU * pp)

        return float(loss.item())


# --------------------------------- training ---------------------------------
def make_env(render: bool = False) -> gym.Env:
    return gym.make(ENV_ID, render_mode="human" if render else None)


def action_grid(env: gym.Env) -> np.ndarray:
    """Evenly spaced torques covering the continuous action range."""
    low, high = float(env.action_space.low[0]), float(env.action_space.high[0])
    return np.linspace(low, high, N_ACTIONS, dtype=np.float32)


def train(episodes: int, seed: int) -> list[float]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = make_env()
    torques = action_grid(env)
    agent = DQNAgent(env.observation_space.shape[0], N_ACTIONS)

    episode_returns: list[float] = []
    for ep in range(1, episodes + 1):
        state, _ = env.reset(seed=seed + ep)
        ep_return = 0.0
        done = False
        while not done:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step([torques[action]])
            done = terminated or truncated
            agent.buffer.push(state, action, reward, next_state, done)
            agent.learn()
            agent.steps_done += 1
            state = next_state
            ep_return += float(reward)

        episode_returns.append(ep_return)
        if ep % 10 == 0:
            avg = np.mean(episode_returns[-20:])
            print(
                f"episode {ep:4d} | return {ep_return:8.1f} | "
                f"avg(20) {avg:8.1f} | eps {agent.epsilon():.3f}"
            )

    env.close()

    RESULTS_DIR.mkdir(exist_ok=True)
    torch.save(agent.policy_net.state_dict(), RESULTS_DIR / "dqn_pendulum.pt")
    with open(RESULTS_DIR / "rewards.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "return"])
        writer.writerows(enumerate(episode_returns, start=1))
    print(f"\nmodel and rewards saved in {RESULTS_DIR}")
    return episode_returns


# ---------------------------------- plotting --------------------------------
def plot_returns(returns: list[float]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = min(20, len(returns))
    smoothed = np.convolve(returns, np.ones(window) / window, mode="valid")

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")

    episodes = np.arange(1, len(returns) + 1)
    ax.plot(episodes, returns, color="#9ec5f4", linewidth=1.0,
            label="Episode return")
    ax.plot(episodes[window - 1:], smoothed, color="#2a78d6", linewidth=2.0,
            label=f"{window}-episode moving average")

    ax.set_xlabel("Episode", color="#52514e")
    ax.set_ylabel("Return (sum of rewards)", color="#52514e")
    ax.set_title("DQN on Pendulum-v1 — training curve", color="#0b0b0b", loc="left")
    ax.grid(True, color="#e1e0d9", linewidth=0.8)
    ax.tick_params(colors="#898781")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.legend(frameon=False, labelcolor="#52514e")

    fig.tight_layout()
    out = RESULTS_DIR / "training_curve.png"
    fig.savefig(out)
    print(f"training curve saved to {out}")


# --------------------------------- evaluation -------------------------------
def evaluate(episodes: int, render: bool, seed: int):
    env = make_env(render)
    torques = action_grid(env)
    agent = DQNAgent(env.observation_space.shape[0], N_ACTIONS)
    weights = RESULTS_DIR / "dqn_pendulum.pt"
    agent.policy_net.load_state_dict(torch.load(weights, map_location=DEVICE))
    agent.policy_net.eval()

    returns = []
    for ep in range(episodes):
        state, _ = env.reset(seed=seed + ep)
        ep_return, done = 0.0, False
        while not done:
            action = agent.select_action(state, greedy=True)
            state, reward, terminated, truncated, _ = env.step([torques[action]])
            done = terminated or truncated
            ep_return += float(reward)
        returns.append(ep_return)
        print(f"eval episode {ep + 1}: return {ep_return:.1f}")
    env.close()
    print(f"\naverage return over {episodes} episodes: {np.mean(returns):.1f}")


# ------------------------------------ main -----------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DQN on Pendulum-v1")
    parser.add_argument("--episodes", type=int, default=300,
                        help="number of training (or eval) episodes")
    parser.add_argument("--eval", action="store_true",
                        help="evaluate the saved model instead of training")
    parser.add_argument("--render", action="store_true",
                        help="show the animation window during --eval")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print(f"device: {DEVICE}")
    if args.eval:
        evaluate(min(args.episodes, 10), args.render, args.seed)
    else:
        returns = train(args.episodes, args.seed)
        plot_returns(returns)
