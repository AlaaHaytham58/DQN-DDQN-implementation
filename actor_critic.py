"""Separate categorical policy and scalar value networks for discrete control."""
import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, n_obs, n_actions, hidden=128):
        super().__init__()

        def mlp(outputs):
            return nn.Sequential(nn.Linear(n_obs, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, outputs))

        self.actor = mlp(n_actions)
        self.critic = mlp(1)

    def forward(self, obs):
        return Categorical(logits=self.actor(obs)), self.critic(obs).squeeze(-1)

    def evaluate_actions(self, obs, actions):
        policy, values = self(obs)
        return policy.log_prob(actions), policy.entropy(), values

    @torch.inference_mode()
    def act(self, observation, deterministic=True):
        device = next(self.parameters()).device
        obs = torch.as_tensor(observation, dtype=torch.float32, device=device)
        logits = self.actor(obs)
        action = logits.argmax(-1) if deterministic else Categorical(logits=logits).sample()
        return action.item()
