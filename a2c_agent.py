"""One full-rollout Adam update per fresh batch of on-policy transitions."""
import torch
from torch.nn.utils import clip_grad_norm_

from actor_critic import ActorCritic
from buffers import RolloutBuffer, collect_rollout


def update_a2c(model, optimizer, buffer, cfg):
    advantages, returns = buffer.gae(cfg["gamma"], cfg["gae_lambda"], cfg["normalize_advantages"])
    obs = torch.stack([s.obs for s in buffer.steps])
    actions = torch.stack([s.action for s in buffer.steps])
    # Rebuild the graph only for the update. Collection uses no gradients.
    log_probs, entropy, values = model.evaluate_actions(obs, actions)
    actor_loss = -(log_probs * advantages).mean()
    critic_loss = (values - returns).square().mean()
    loss = actor_loss + cfg["value_coef"] * critic_loss - cfg["entropy_coef"] * entropy.mean()

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = clip_grad_norm_(model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
    optimizer.step()
    return dict(actor_loss=actor_loss.item(), critic_loss=critic_loss.item(),
                total_loss=loss.item(), entropy=entropy.mean().item(),
                mean_advantage=advantages.mean().item(), grad_norm=norm.item())


def train_a2c(training, device, folder):
    cfg = training.cfg
    model = ActorCritic(training.n_obs, training.n_actions, cfg["hidden"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    buffer = RolloutBuffer()
    while not training.finished:
        collect_rollout(training, model, buffer, device)
        training.log_update(**update_a2c(model, optimizer, buffer, cfg))
        buffer.clear()

    torch.save(dict(model_state=model.state_dict(), n_obs=training.n_obs,
                    n_actions=training.n_actions, hidden=cfg["hidden"],
                    env=cfg["env"], algo="a2c", config=cfg), folder / "a2c.pt")
    return model.eval().act


def load_a2c(path, device="cpu"):
    """Restore a policy for evaluation or recording without a training environment."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["algo"] != "a2c":
        raise ValueError("Expected an A2C checkpoint")
    model = ActorCritic(checkpoint["n_obs"], checkpoint["n_actions"], checkpoint["hidden"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval().act
