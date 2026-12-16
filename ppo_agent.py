"""Clipped PPO for categorical policies, using the shared on-policy collector."""
from collections import Counter

import torch
from torch.nn.utils import clip_grad_norm_

from actor_critic import ActorCritic
from buffers import RolloutBuffer, collect_rollout


def clipped_loss(new_log_probs, old_log_probs, advantages, epsilon):
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    # Multiply before taking the minimum: a negative advantage reverses the order.
    loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
    return loss, ratio, log_ratio


def update_ppo(model, optimizer, buffer, cfg):
    obs = torch.stack([s.obs for s in buffer.steps])
    actions = torch.stack([s.action for s in buffer.steps])
    # Freeze the behavior policy and rollout-wide targets across all epochs.
    old = torch.stack([s.log_prob for s in buffer.steps]).detach()
    advantages, returns = buffer.gae(cfg["gamma"], cfg["gae_lambda"], cfg["normalize_advantages"])
    totals = Counter()
    updates = 0
    epsilon = cfg["clip_epsilon"]
    for _ in range(cfg["epochs"]):
        order = torch.randperm(len(obs), device=obs.device)
        for idx in order.split(cfg["minibatch_size"]):
            new, entropy, values = model.evaluate_actions(obs[idx], actions[idx])
            actor, ratio, log_ratio = clipped_loss(new, old[idx], advantages[idx], epsilon)
            critic = (values - returns[idx]).square().mean()
            loss = actor + cfg["value_coef"] * critic - cfg["entropy_coef"] * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = clip_grad_norm_(model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            updates += 1

            with torch.no_grad():
                metrics = dict(actor_loss=actor, critic_loss=critic, total_loss=loss,
                               entropy=entropy.mean(), mean_ratio=ratio.mean(),
                               approx_kl=(ratio - 1 - log_ratio).mean(),
                               clip_fraction=((ratio - 1).abs() > epsilon).float().mean())
                # A short final batch contributes in proportion to its sample count.
                for name, value in metrics.items():
                    totals[name] += value.item() * len(idx)
                totals["grad_norm"] += norm.item()

    result = {k: v / (updates if k == "grad_norm" else len(obs) * cfg["epochs"])
              for k, v in totals.items()}
    result.update(epochs=cfg["epochs"], minibatch_updates=updates)
    return result


def train_ppo(training, device, folder):
    cfg = training.cfg
    model = ActorCritic(training.n_obs, training.n_actions, cfg["hidden"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    buffer = RolloutBuffer()
    while not training.finished:
        collect_rollout(training, model, buffer, device)
        training.log_update(**update_ppo(model, optimizer, buffer, cfg))
        buffer.clear()

    torch.save(dict(model_state=model.state_dict(), n_obs=training.n_obs,
                    n_actions=training.n_actions, hidden=cfg["hidden"],
                    env=cfg["env"], algo="ppo", config=cfg), folder / "ppo.pt")
    return model.eval().act


def load_ppo(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["algo"] != "ppo":
        raise ValueError("Expected a PPO checkpoint")
    model = ActorCritic(checkpoint["n_obs"], checkpoint["n_actions"], checkpoint["hidden"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval().act
