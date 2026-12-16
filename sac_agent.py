"""Discrete-action Soft Actor-Critic (Christodoulou 2019) on the shared Training loop.

Expectations over the next action are computed exactly from the policy's probabilities,
so no reparameterisation is needed. One gradient update per environment step after warm-up.
"""
import copy
import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def mlp(n_in, n_out, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


class SACActor(nn.Module):
    def __init__(self, n_obs, n_actions, hidden=128):
        super().__init__()
        self.net = mlp(n_obs, n_actions, hidden)

    def forward(self, obs):
        logits = self.net(obs)
        return F.softmax(logits, -1), F.log_softmax(logits, -1)

    @torch.inference_mode()
    def act(self, observation, deterministic=True):
        device = next(self.parameters()).device
        logits = self.net(torch.as_tensor(observation, dtype=torch.float32, device=device))
        if deterministic:
            return logits.argmax(-1).item()
        return torch.distributions.Categorical(logits=logits).sample().item()


class TwinQ(nn.Module):
    """Two independent critics, each returning Q(s, a) for every action."""

    def __init__(self, n_obs, n_actions, hidden=128):
        super().__init__()
        self.q1 = mlp(n_obs, n_actions, hidden)
        self.q2 = mlp(n_obs, n_actions, hidden)

    def forward(self, obs):
        return self.q1(obs), self.q2(obs)


class ReplayBuffer:
    """Circular buffer. Stores terminated (not truncated) so time limits still bootstrap."""

    def __init__(self, capacity, n_obs):
        self.obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.next_obs = np.zeros((capacity, n_obs), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0

    def __len__(self):
        return self.size

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.pos
        self.obs[i], self.next_obs[i] = obs, next_obs
        self.actions[i], self.rewards[i], self.terminated[i] = action, reward, float(terminated)
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        # np.random is seeded by experiment.seed_everything, so sampling is reproducible.
        idx = np.random.randint(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(a[idx], device=device) for a in
                     (self.obs, self.actions, self.rewards, self.next_obs, self.terminated))


@torch.no_grad()
def soft_update(target, source, tau):
    for t, s in zip(target.parameters(), source.parameters()):
        t.lerp_(s, tau)


@torch.no_grad()
def soft_targets(actor, target_critic, rewards, next_obs, terminated, gamma, alpha):
    """y = r + gamma * (1 - terminated) * sum_a' pi(a'|s') [min Q_target(s', a') - alpha log pi(a'|s')]."""
    probs, log_probs = actor(next_obs)
    q1, q2 = target_critic(next_obs)
    soft_value = (probs * (torch.min(q1, q2) - alpha * log_probs)).sum(-1)
    return rewards + gamma * (1.0 - terminated) * soft_value


class SAC:
    def __init__(self, n_obs, n_actions, cfg, device):
        self.cfg = cfg
        self.actor = SACActor(n_obs, n_actions, cfg["hidden"]).to(device)
        self.critic = TwinQ(n_obs, n_actions, cfg["hidden"]).to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(cfg["init_alpha"]), device=device, requires_grad=True)
        self.max_log_alpha = math.log(cfg["max_alpha"])
        self.target_entropy = cfg["target_entropy_ratio"] * math.log(n_actions)
        # The grid learning rate drives every optimiser, so "lr" means the same for all algorithms.
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg["lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["lr"])
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg["lr"])

    def update(self, batch):
        obs, actions, rewards, next_obs, terminated = batch
        alpha = self.log_alpha.exp().detach()

        y = soft_targets(self.actor, self.target, rewards, next_obs, terminated, self.cfg["gamma"], alpha)
        q1, q2 = self.critic(obs)
        q1a = q1.gather(1, actions[:, None]).squeeze(1)
        q2a = q2.gather(1, actions[:, None]).squeeze(1)
        critic_loss = F.mse_loss(q1a, y) + F.mse_loss(q2a, y)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()

        probs, log_probs = self.actor(obs)
        with torch.no_grad():
            q = torch.min(*self.critic(obs))
        actor_loss = (probs * (alpha * log_probs - q)).sum(-1).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        # alpha falls when the policy is more random than the target, rises when it is less.
        entropy = -(probs.detach() * log_probs.detach()).sum(-1)
        alpha_loss = (self.log_alpha * (entropy - self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        # Once the policy is deterministic its entropy gradient vanishes, so alpha would grow without
        # bound until the soft targets overflow. Healthy runs never leave [0, init_alpha], so this cap
        # leaves them unchanged.
        with torch.no_grad():
            self.log_alpha.clamp_(max=self.max_log_alpha)

        soft_update(self.target, self.critic, self.cfg["tau"])
        return dict(critic_loss=critic_loss.item(), actor_loss=actor_loss.item(),
                    alpha=alpha.item(), alpha_loss=alpha_loss.item(),
                    entropy=entropy.mean().item(), q_mean=q1a.mean().item())


def train_sac(training, device, folder):
    cfg = training.cfg
    agent = SAC(training.n_obs, training.n_actions, cfg, device)
    replay = ReplayBuffer(cfg["buffer_size"], training.n_obs)
    sums, count = defaultdict(float), 0
    obs = training.obs
    while not training.finished:
        if training.steps < cfg["learning_starts"]:
            action = int(training.env.action_space.sample())
        else:
            action = agent.actor.act(obs, deterministic=False)
        next_obs, reward, terminated, truncated, _ = training.step(action)
        replay.add(obs, action, reward, next_obs, terminated)
        if (terminated or truncated) and not training.finished:
            obs = training.reset()
        else:
            obs = next_obs

        if training.steps >= cfg["learning_starts"]:
            for key, value in agent.update(replay.sample(cfg["batch_size"], device)).items():
                sums[key] += value
            count += 1
        # Averaged logging keeps W&B overhead out of train_time_sec.
        if count and (training.steps % cfg["log_every"] == 0 or training.finished):
            training.log_update(**{k: v / count for k, v in sums.items()}, updates=count)
            sums.clear()
            count = 0

    torch.save(dict(actor_state=agent.actor.state_dict(), critic_state=agent.critic.state_dict(),
                    log_alpha=agent.log_alpha.item(), n_obs=training.n_obs,
                    n_actions=training.n_actions, hidden=cfg["hidden"], env=cfg["env"],
                    algo="sac", config=cfg), folder / "sac.pt")
    return agent.actor.eval().act


def load_sac(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["algo"] != "sac":
        raise ValueError("Expected a SAC checkpoint")
    actor = SACActor(checkpoint["n_obs"], checkpoint["n_actions"], checkpoint["hidden"])
    actor.load_state_dict(checkpoint["actor_state"])
    return actor.to(device).eval().act
