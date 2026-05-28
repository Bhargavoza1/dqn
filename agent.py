"""
DQN Agent
=========
Ties everything together: Q-network, target network, replay buffer,
ε-greedy exploration, and the training step.

Two key tricks beyond tabular Q-Learning:

1. **Experience Replay** (see replay_buffer.py)
   Train on random batches, not sequential transitions.

2. **Target Network**
   In tabular TD:  Q(s,a) += α · [r + γ · max Q(s') − Q(s,a)]
   The same Q is used for both the prediction and the target.
   With a neural net this is unstable — you're chasing a moving target.

   Solution: keep a frozen copy (target network) for computing targets.
   Update it slowly by copying weights every N steps.

   TD target = r + γ · max Q_target(s', a')     ← frozen network
   Loss      = (TD target − Q_online(s, a))²     ← train this network
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random

from network import QNetwork
from replay_buffer import ReplayBuffer


class DQNAgent:
    """
    DQN agent with ε-greedy exploration, experience replay, and target network.
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        lr=1e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_capacity=100_000,
        batch_size=64,
        target_update_freq=1000,
        device=None,
    ):
        """
        Parameters
        ----------
        state_dim          : int   – dimensionality of state (8 for LunarLander)
        action_dim         : int   – number of actions (4 for LunarLander)
        lr                 : float – learning rate for Adam optimizer
        gamma              : float – discount factor
        epsilon_start      : float – initial exploration rate (100% random)
        epsilon_end        : float – minimum exploration rate
        epsilon_decay      : float – multiply ε by this after each episode
        buffer_capacity    : int   – replay buffer size
        batch_size         : int   – mini-batch size for training
        target_update_freq : int   – copy weights to target network every N steps
        device             : str   – 'cuda' or 'cpu'
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        # ── Epsilon schedule ──
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # ── Networks ──
        # Online network: the one we train
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        # Target network: frozen copy for stable TD targets
        self.target_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()  # never train this one directly

        # ── Optimizer & loss ──
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

        # ── Replay buffer ──
        self.buffer = ReplayBuffer(capacity=buffer_capacity)

        # Step counter for target network updates
        self.step_count = 0

    def select_action(self, state):
        """
        ε-greedy action selection.

        With probability ε: random action (explore)
        With probability 1-ε: argmax Q(state) (exploit)
        """
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        # No gradient needed for action selection
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_t)
            return q_values.argmax(dim=1).item()

    def store_transition(self, state, action, reward, next_state, done):
        """Push one transition into the replay buffer."""
        self.buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        """
        Sample a batch from replay buffer and do one gradient step.

        This is the core DQN update:
            1. Sample random batch from buffer
            2. Compute TD targets using target network
            3. Compute current Q-values using online network
            4. Minimize MSE loss between them
            5. Periodically copy online → target network

        Returns
        -------
        loss : float or None (if buffer too small to sample)
        """
        if len(self.buffer) < self.batch_size:
            return None

        # ── 1. Sample random batch ──
        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size
        )

        states_t = torch.FloatTensor(states).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # ── 2. Compute TD targets using frozen target network ──
        #
        #   target = r + γ · max_a' Q_target(s', a')
        #   If done (terminal state), target = r (no future)
        #
        with torch.no_grad():
            next_q_values = self.target_network(next_states_t)     # (batch, actions)
            max_next_q = next_q_values.max(dim=1)[0]               # (batch,)
            td_targets = rewards_t + self.gamma * max_next_q * (1 - dones_t)

        # ── 3. Compute current Q-values for the actions we actually took ──
        #
        #   Q_online(s, a) — only for the action that was taken, not all 4
        #
        current_q_values = self.q_network(states_t)                # (batch, actions)
        current_q = current_q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # ── 4. Minimize MSE loss ──
        #
        #   loss = (td_target − Q_online(s,a))²
        #
        loss = self.loss_fn(current_q, td_targets)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        # ── 5. Periodically update target network ──
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def save(self, path):
        """Save model weights."""
        torch.save(self.q_network.state_dict(), path)

    def load(self, path):
        """Load model weights."""
        self.q_network.load_state_dict(torch.load(path, weights_only=True))
        self.target_network.load_state_dict(self.q_network.state_dict())
