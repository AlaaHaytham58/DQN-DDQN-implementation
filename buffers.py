"""Ordered on-policy data for one rollout, potentially spanning several episodes."""
from typing import NamedTuple

import torch

from experiment import rollout_masks


class Transition(NamedTuple):
    obs: torch.Tensor
    action: torch.Tensor
    reward: float
    value: torch.Tensor
    next_value: torch.Tensor
    log_prob: torch.Tensor
    terminated: bool
    truncated: bool


class RolloutBuffer:
    def __init__(self):
        self.steps = []

    def add(self, step):
        self.steps.append(step)

    def clear(self):
        self.steps.clear()

    @torch.no_grad()
    def gae(self, gamma, gae_lambda, normalize=False):
        """Return detached actor advantages and unnormalized critic targets."""
        values = torch.stack([s.value for s in self.steps])
        advantages = torch.empty_like(values)
        # A rollout cut has no later residuals, but still includes the next value.
        carry = 0.0
        for i in reversed(range(len(self.steps))):
            s = self.steps[i]
            bootstrap, continuation = rollout_masks(s.terminated, s.truncated)
            # A timeout can bootstrap from the final observation. Neither kind
            # of episode boundary can carry advantages back from a reset.
            delta = s.reward + gamma * bootstrap * s.next_value - s.value
            carry = delta + gamma * gae_lambda * continuation * carry
            advantages[i] = carry

        returns = advantages + values
        if normalize and len(self.steps) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        return advantages, returns


@torch.no_grad()
def collect_rollout(training, model, buffer, device):
    for _ in range(training.cfg["rollout_length"]):
        if training.finished:
            break
        obs = torch.tensor(training.obs, dtype=torch.float32, device=device)
        policy, value = model(obs)
        action = policy.sample()
        next_obs, reward, term, trunc, _ = training.step(action.item())
        # Evaluate before reset, even at a time limit or the last budgeted step.
        final = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
        next_value = model.critic(final).squeeze(-1)
        buffer.add(Transition(obs, action, float(reward), value, next_value,
                              policy.log_prob(action), term, trunc))
        if (term or trunc) and not training.finished:
            training.reset()
