# DQN — LunarLander

Deep Q-Network applied to Gymnasium's LunarLander-v3. This is the natural
next step after tabular RL — replacing Q tables with neural networks.

## Quick Start

```bash
pip install gymnasium torch matplotlib numpy
python train.py        # train the agent (~400-600 episodes to solve)
python play.py         # watch the trained agent land
```

## What DQN Is

DQN is **tabular Q-Learning scaled up with a neural network**. The algorithm
is the same TD bootstrap:

```
Tabular:  Q[s][a]      += α · (r + γ · max Q[s'] − Q[s][a])
DQN:      Q_net(s, a)  trained to minimize (r + γ · max Q_target(s') − Q_net(s, a))²
```

But neural networks are unstable learners. Two tricks make it work:

### 1. Experience Replay

Don't train on transitions in order — store them in a big buffer and sample
random mini-batches. This breaks correlation between consecutive samples and
gives the network diverse training data.

### 2. Target Network

In tabular TD, the same Q table is used for both prediction and target. With a
neural net this causes instability — you're training toward a moving target.

Solution: keep a frozen copy of the network (target network) for computing TD
targets. Update it by copying weights every 1,000 steps.

```
TD target = r + γ · max Q_TARGET(s', a')      ← frozen, stable
Loss      = (TD target − Q_ONLINE(s, a))²      ← this one gets trained
```

## How It Connects to Tabular RL

```
Tabular Q-Learning          DQN
──────────────────          ───
Q table (21 entries)   →    Q neural network (thousands of parameters)
Direct table update    →    Gradient descent on MSE loss
No replay needed       →    Experience replay (break correlation)
No target network      →    Target network (stabilise bootstrap)
Discrete states only   →    Continuous states (8 floats)
Same TD update              Same TD update
Same ε-greedy               Same ε-greedy
Same bootstrapping          Same bootstrapping
```

The core idea never changed. Everything new in DQN is about making neural
networks behave when plugged into the TD update.

## LunarLander Environment

```
State:    8 continuous values
          (x, y, vx, vy, angle, angular_velocity, left_leg, right_leg)

Actions:  4 discrete
          0 = do nothing
          1 = fire left engine
          2 = fire main engine
          3 = fire right engine

Reward:   +100 to +140 for landing on pad
          −100 for crashing
          Small shaping rewards for moving toward pad
          −0.3 per main engine fire (fuel cost)

Solved:   average reward ≥ 200 over 100 consecutive episodes
```

## Project Structure

```
dqn_lunarlander/
├── train.py          Training loop — run this first
├── play.py           Watch trained agent — run after training
├── agent.py          DQN agent (ε-greedy, training step, target network)
├── network.py        Q-network (state → Q-values, simple feedforward)
└── replay_buffer.py  Experience replay (circular buffer, random sampling)
```

## Hyperparameters

| Parameter            | Default   | Effect                                    |
|----------------------|-----------|-------------------------------------------|
| `LR`                 | 5e-4      | Adam learning rate                        |
| `GAMMA`              | 0.99      | Discount factor                           |
| `EPSILON_START`      | 1.0       | Start fully random                        |
| `EPSILON_END`        | 0.01      | Minimum exploration                       |
| `EPSILON_DECAY`      | 0.995     | Multiply ε by this after each episode     |
| `BUFFER_CAPACITY`    | 100,000   | Replay buffer size                        |
| `BATCH_SIZE`         | 64        | Mini-batch for each training step         |
| `TARGET_UPDATE_FREQ` | 1,000     | Copy online → target every N steps        |
| `N_EPISODES`         | 800       | Total training episodes                   |

 