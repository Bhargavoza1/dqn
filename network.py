"""
Q-Network
=========
In tabular Q-Learning, Q was a dict: Q[state][action] → float.
Here Q is a neural network: Q_network(state) → [value_for_each_action].

LunarLander has 8 continuous state variables:
    (x, y, vx, vy, angle, angular_vel, left_leg_contact, right_leg_contact)

You can't build a table for continuous inputs — that's why we need a network.

Architecture:  state (8) → 128 → 128 → actions (4)
"""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    Simple feedforward network that maps state → Q-values for each action.

    Input:  state vector (8 dims for LunarLander)
    Output: Q-value for each of the 4 actions
            [do nothing, fire left, fire main, fire right]
    """

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        """
        Parameters
        ----------
        x : torch.Tensor of shape (batch, state_dim)

        Returns
        -------
        Q-values : torch.Tensor of shape (batch, action_dim)
        """
        return self.net(x)
