"""DQN and Double DQN (DDQN) agent in PyTorch.

The only difference between the two is how the TARGET value is computed:
  DQN : y = r + gamma * max_a' Q_target(s', a')
  DDQN: y = r + gamma * Q_target(s', argmax_a' Q_policy(s', a'))
DDQN picks the action with the policy net and evaluates it with the target
net, which reduces DQN's over-estimation of Q-values.
"""
import math
import random
from collections import deque, namedtuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward", "done"))


class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class QNetwork(nn.Module):
    def __init__(self, n_obs, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, n_obs, n_actions, cfg, device):
        self.cfg = cfg
        self.device = device
        self.n_actions = n_actions
        self.double = cfg["algo"] == "ddqn"

        self.policy_net = QNetwork(n_obs, n_actions, cfg["hidden"]).to(device)
        self.target_net = QNetwork(n_obs, n_actions, cfg["hidden"]).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.optimizer = torch.optim.AdamW(self.policy_net.parameters(), lr=cfg["lr"], amsgrad=True)
        self.memory = ReplayMemory(cfg["memory_size"])
        self.steps_done = 0

    # ---------- acting ----------
    def epsilon(self):
        c = self.cfg
        return c["eps_end"] + (c["eps_start"] - c["eps_end"]) * math.exp(-self.steps_done / c["eps_decay"])

    def select_action(self, state, greedy=False):
        """state: tensor of shape (1, n_obs). Returns tensor (1, 1)."""
        if not greedy:
            eps = self.epsilon()
            self.steps_done += 1
            if random.random() < eps:
                return torch.tensor([[random.randrange(self.n_actions)]], device=self.device)
        with torch.no_grad():
            return self.policy_net(state).argmax(dim=1, keepdim=True)

    # ---------- learning ----------
    def optimize(self):
        bs = self.cfg["batch_size"]
        if len(self.memory) < bs:
            return None
        batch = Transition(*zip(*self.memory.sample(bs)))

        states = torch.cat(batch.state)
        actions = torch.cat(batch.action)
        rewards = torch.cat(batch.reward)
        next_states = torch.cat(batch.next_state)
        dones = torch.cat(batch.done)

        q_sa = self.policy_net(states).gather(1, actions).squeeze(1)

        with torch.no_grad():
            if self.double:
                best_a = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, best_a).squeeze(1)
            else:
                next_q = self.target_net(next_states).max(dim=1).values
            target = rewards + self.cfg["gamma"] * next_q * (1 - dones)

        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()
        return loss.item()

    def soft_update_target(self):
        tau = self.cfg["tau"]
        t, p = self.target_net.state_dict(), self.policy_net.state_dict()
        for k in p:
            t[k] = p[k] * tau + t[k] * (1 - tau)
        self.target_net.load_state_dict(t)
