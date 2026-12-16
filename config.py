"""Assignment 3 defaults and separate Assignment 4 CLI options."""
import argparse
import math
import os

WANDB_ENTITY = "alaa-abdelaziz04-cairo-university"
WANDB_PROJECT = "CMPS458-A4-Actor-Critic"

DEFAULTS = {
    "CartPole-v1": dict(episodes=500, gamma=0.99, lr=3e-4, eps_decay=2500, memory_size=10000, batch_size=128),
    "Acrobot-v1": dict(episodes=300, gamma=0.99, lr=1e-3, eps_decay=5000, memory_size=50000, batch_size=128),
    "MountainCar-v0": dict(episodes=700, gamma=0.99, lr=1e-3, eps_decay=20000, memory_size=50000, batch_size=128),
}
ACTOR_CRITIC = ("a2c", "ppo", "sac")


def actor_args(argv):
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--algo")
    p = argparse.ArgumentParser(description="Assignment 4 (A2C, PPO and discrete SAC)")
    algo = probe.parse_known_args(argv)[0].algo
    if algo == "sac":
        p.add_argument("--buffer_size", type=int, default=100_000)
        p.add_argument("--batch_size", type=int, default=128)
        p.add_argument("--tau", type=float, default=.005, help="Polyak factor for the target critics")
        p.add_argument("--learning_starts", type=int, default=1000, help="Uniform random steps before updates")
        p.add_argument("--target_entropy_ratio", type=float, default=.7,
                       help="Target entropy as a fraction of log(n_actions); 0.98 made alpha diverge on CartPole")
        p.add_argument("--init_alpha", type=float, default=1.)
        p.add_argument("--max_alpha", type=float, default=10.,
                       help="Upper bound on alpha; without it alpha reached 1e34 on MountainCar and the run went NaN")
        p.add_argument("--log_every", type=int, default=1000, help="Average update metrics over this many steps")
    if algo == "ppo":
        p.add_argument("--minibatch_size", type=int, default=64)
        p.add_argument("--epochs", type=int, default=10)
        p.add_argument("--clip_epsilon", type=float, default=.2)
        p.add_argument("--no_normalize_advantages", dest="normalize_advantages", action="store_false")
    if algo in ("a2c", "ppo"):
        p.add_argument("--rollout_length", type=int, default=1024 if algo == "ppo" else 32)
        p.add_argument("--gae_lambda", type=float, default=.95)
        p.add_argument("--value_coef", type=float, default=.5)
        p.add_argument("--entropy_coef", type=float, default=.01)
        p.add_argument("--max_grad_norm", type=float, default=.5)
        p.add_argument("--normalize_advantages", action="store_true", default=algo == "ppo")
        p.add_argument("--optimizer", choices=["adam"], default="adam")
    p.add_argument("--algo", required=True, choices=ACTOR_CRITIC)
    p.add_argument("--env", choices=DEFAULTS, default="CartPole-v1")
    p.add_argument("--episodes", type=int)
    p.add_argument("--total_steps", type=int, help="Stop at this step or the episode limit, whichever comes first")
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--lr", type=float, default=3e-4 if algo in ("ppo", "sac") else 1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--test_episodes", type=int, default=100)
    p.add_argument("--eval_seed", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--wandb_mode", choices=("disabled", "offline", "online"), default="disabled")
    p.add_argument("--team_member", default=os.getenv("A4_TEAM_MEMBER"),
                   help="Team member label for comparisons (defaults to the local username)")
    p.add_argument("--phase", default="preliminary", help="Experiment group in W&B")
    p.add_argument("--name")
    p.add_argument("--output_dir", default="assignment4")
    p.add_argument("--diagnostics", action="store_true")
    p.add_argument("--no_video", action="store_true")
    cfg = vars(p.parse_args(argv))
    if cfg["eval_seed"] < 0:
        p.error("--eval_seed must be nonnegative")
    if algo == "ppo":
        if cfg["minibatch_size"] < 1 or cfg["epochs"] < 1 or not 0 < cfg["clip_epsilon"] < 1:
            p.error("Require positive minibatch size and epochs, and clip epsilon in (0, 1)")
    if algo == "sac":
        if not 1 <= cfg["batch_size"] <= cfg["buffer_size"] or cfg["learning_starts"] < 0 or cfg["log_every"] < 1:
            p.error("Require 1 <= batch size <= buffer size, nonnegative warm-up and positive log interval")
        if not 0 < cfg["tau"] <= 1 or not 0 <= cfg["target_entropy_ratio"] <= 1 or not 0 < cfg["init_alpha"] <= cfg["max_alpha"] < math.inf:
            p.error("Require tau in (0, 1], target entropy ratio in [0, 1] and 0 < initial alpha <= max alpha < inf")
    if algo in ("a2c", "ppo"):
        if cfg["rollout_length"] < 1 or not 0 <= cfg["gae_lambda"] <= 1:
            p.error("Require a positive rollout length and lambda in [0, 1]")
        if not 0 < cfg["max_grad_norm"] < math.inf:
            p.error("Require a finite positive gradient norm limit")
        if any(not 0 <= cfg[k] < math.inf for k in ("value_coef", "entropy_coef")):
            p.error("Loss coefficients must be finite and nonnegative")
    if cfg["episodes"] is None:
        cfg["episodes"] = DEFAULTS[cfg["env"]]["episodes"]
    for key in ("episodes", "total_steps", "hidden", "test_episodes"):
        if cfg[key] is not None and cfg[key] < 1:
            p.error(f"--{key} must be positive")
    if not 0 <= cfg["gamma"] <= 1 or not 0 < cfg["lr"] < float("inf"):
        p.error("Require gamma in [0, 1] and a finite positive learning rate")
    if not 0 <= cfg["seed"] < 2**32:
        p.error("Seed must be an unsigned 32-bit integer")
    return cfg
