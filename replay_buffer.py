"""
Replay Buffer
=============
DQN's first big trick: experience replay.

Problem:  if you train on transitions in order (s1→s2→s3→...),
          consecutive samples are correlated. Neural nets hate correlated
          data — they overfit to recent patterns and forget old ones.

Solution: store all transitions in a big buffer, sample random mini-batches.
          This breaks the correlation and gives the network a diverse mix
          of old and new experiences.

The buffer is a fixed-size circular queue. When full, oldest transitions
get overwritten.
"""

import random
import numpy as np
from collections import deque


class ReplayBuffer:
    """
    Fixed-size circular buffer that stores (state, action, reward, next_state, done)
    tuples and returns random mini-batches.
    """

    def __init__(self, capacity=100_000):
        """
        Parameters
        ----------
        capacity : int – max number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Store one transition."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        Sample a random mini-batch.

        Returns
        -------
        states      : np.ndarray (batch, state_dim)
        actions     : np.ndarray (batch,)
        rewards     : np.ndarray (batch,)
        next_states : np.ndarray (batch, state_dim)
        dones       : np.ndarray (batch,)   – 1.0 if terminal, 0.0 otherwise
        """
        batch = random.sample(self.buffer, batch_size)

        states = np.array([t[0] for t in batch], dtype=np.float32)
        actions = np.array([t[1] for t in batch], dtype=np.int64)
        rewards = np.array([t[2] for t in batch], dtype=np.float32)
        next_states = np.array([t[3] for t in batch], dtype=np.float32)
        dones = np.array([t[4] for t in batch], dtype=np.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)
