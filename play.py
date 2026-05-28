"""
Watch Trained Agent
====================
Run after training:
    python play.py

Opens a window showing the agent playing LunarLander using the
trained Q-network. No exploration — pure greedy (best action always).
"""

import gymnasium as gym
import torch
import numpy as np

from network import QNetwork

ENV_NAME = "LunarLander-v3"
MODEL_PATH = "dqn_lunarlander.pth"
N_EPISODES = 5


def play():
    """Load trained model and watch it play."""

    # ── Setup ──
    env = gym.make(ENV_NAME, render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Load trained Q-network ──
    q_network = QNetwork(state_dim, action_dim).to(device)
    q_network.load_state_dict(torch.load(MODEL_PATH, weights_only=True,
                                         map_location=device))
    q_network.eval()
    print(f"Loaded model from {MODEL_PATH}")

    # ── Play episodes ──
    for ep in range(1, N_EPISODES + 1):
        state, _ = env.reset()
        total_reward = 0.0
        steps = 0

        while True:
            # Greedy action — no epsilon, always pick the best
            with torch.no_grad():
                state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
                q_values = q_network(state_t)
                action = q_values.argmax(dim=1).item()

            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        print(f"Episode {ep}: reward = {total_reward:.1f}, steps = {steps}")

    env.close()


if __name__ == "__main__":
    play()
