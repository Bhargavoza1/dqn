"""
Train DQN on LunarLander-v3
=============================
Run:
    python train.py

LunarLander-v3:
    State:   8 continuous values (position, velocity, angle, leg contact)
    Actions: 4 discrete (do nothing, fire left, fire main, fire right)
    Reward:  +100..+140 for landing on pad, -100 for crash,
             small rewards for moving toward pad, -0.3 per main engine fire
    Solved:  average reward ≥ 200 over 100 episodes

Training should solve the environment in ~400-600 episodes.

Requirements:
    pip install gymnasium torch matplotlib numpy
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import os
import time

from agent import DQNAgent

# ──────────────────────── Hyperparameters ─────────────────────────────────────

ENV_NAME = "LunarLander-v3"
N_EPISODES = 800
MAX_STEPS_PER_EPISODE = 1000

# Agent config
LR = 5e-4
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995
BUFFER_CAPACITY = 100_000
BATCH_SIZE = 64
TARGET_UPDATE_FREQ = 1000

# Logging
PRINT_EVERY = 10
SOLVED_REWARD = 200.0
SAVE_PATH = "dqn_lunarlander.pth"


def train():
    """Main training loop."""

    # ── Create environment ──
    env = gym.make(ENV_NAME)
    state_dim = env.observation_space.shape[0]    # 8
    action_dim = env.action_space.n               # 4

    print(f"Environment: {ENV_NAME}")
    print(f"State dim:   {state_dim}")
    print(f"Action dim:  {action_dim}")
    print(f"Device:      ", end="")

    # ── Create agent ──
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=LR,
        gamma=GAMMA,
        epsilon_start=EPSILON_START,
        epsilon_end=EPSILON_END,
        epsilon_decay=EPSILON_DECAY,
        buffer_capacity=BUFFER_CAPACITY,
        batch_size=BATCH_SIZE,
        target_update_freq=TARGET_UPDATE_FREQ,
    )
    print(agent.device)
    print(f"Training for {N_EPISODES} episodes...\n")

    # ── Training loop ──
    reward_history = []
    loss_history = []
    recent_rewards = deque(maxlen=100)
    best_avg = -float("inf")
    solved = False
    start_time = time.time()

    for episode in range(1, N_EPISODES + 1):
        state, _ = env.reset()
        episode_reward = 0.0
        episode_losses = []

        for step in range(MAX_STEPS_PER_EPISODE):
            # ── 1. Agent picks action (ε-greedy) ──
            action = agent.select_action(state)

            # ── 2. Environment responds ──
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # ── 3. Store transition in replay buffer ──
            agent.store_transition(state, action, reward, next_state, done)

            # ── 4. Train on a random batch from the buffer ──
            loss = agent.train_step()
            if loss is not None:
                episode_losses.append(loss)

            episode_reward += reward
            state = next_state

            if done:
                break

        # ── 5. Decay exploration rate ──
        agent.decay_epsilon()

        # ── Logging ──
        reward_history.append(episode_reward)
        recent_rewards.append(episode_reward)
        avg_reward = np.mean(recent_rewards)
        avg_loss = np.mean(episode_losses) if episode_losses else 0.0
        loss_history.append(avg_loss)

        if avg_reward > best_avg:
            best_avg = avg_reward
            agent.save(SAVE_PATH)

        if episode % PRINT_EVERY == 0:
            elapsed = time.time() - start_time
            print(
                f"Episode {episode:4d}/{N_EPISODES} | "
                f"Reward: {episode_reward:7.1f} | "
                f"Avg(100): {avg_reward:7.1f} | "
                f"ε: {agent.epsilon:.3f} | "
                f"Loss: {avg_loss:.4f} | "
                f"Buffer: {len(agent.buffer):6d} | "
                f"Time: {elapsed:.0f}s"
            )

        # ── Check if solved ──
        if avg_reward >= SOLVED_REWARD and not solved:
            elapsed = time.time() - start_time
            print(f"\n{'='*60}")
            print(f"  SOLVED in {episode} episodes!  Avg reward: {avg_reward:.1f}")
            print(f"  Time: {elapsed:.0f}s")
            print(f"  Model saved to {SAVE_PATH}")
            print(f"{'='*60}\n")
            solved = True
            # Keep training to improve further

    env.close()

    # ── Plot results ──
    _plot_training(reward_history, loss_history)

    if not solved:
        print(f"\nDid not solve in {N_EPISODES} episodes. Best avg: {best_avg:.1f}")
        print("Try: more episodes, different lr, or different epsilon decay.")

    return reward_history


def _plot_training(rewards, losses):
    """Save training curves to a PNG file."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # ── Reward plot ──
    ax1.plot(rewards, alpha=0.3, color="steelblue", label="Episode reward")
    # Rolling average
    if len(rewards) >= 100:
        rolling = np.convolve(rewards, np.ones(100) / 100, mode="valid")
        ax1.plot(range(99, len(rewards)), rolling, color="darkblue",
                 linewidth=2, label="100-episode average")
    ax1.axhline(y=200, color="green", linestyle="--", alpha=0.7, label="Solved (200)")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward")
    ax1.set_title("DQN on LunarLander-v3 — Training Rewards")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ── Loss plot ──
    ax2.plot(losses, alpha=0.5, color="coral")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Average Loss")
    ax2.set_title("Training Loss")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print(f"Training curves saved to training_curves.png")
    plt.close()


if __name__ == "__main__":
    train()
