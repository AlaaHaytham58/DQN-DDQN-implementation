"""Train DQN/DDQN on a Gymnasium env, log to W&B, test 100 episodes, record a video.

Examples:
  python train.py --env CartPole-v1 --algo dqn
  python train.py --env CartPole-v1 --algo ddqn --lr 5e-4 --gamma 0.98
  python train.py --env MountainCar-v0 --algo ddqn --episodes 800
"""
import argparse
import os
import time

import gymnasium as gym
import numpy as np
import torch
import wandb
from gymnasium.wrappers import RecordVideo

from dqn_agent import DQNAgent

# Reasonable starting hyperparameters per environment (tune these in the sweep).
DEFAULTS = {
    "CartPole-v1":    dict(episodes=500, gamma=0.99, lr=3e-4, eps_decay=2500,  memory_size=10000, batch_size=128),
    "Acrobot-v1":     dict(episodes=300, gamma=0.99, lr=1e-3, eps_decay=5000,  memory_size=50000, batch_size=128),
    "MountainCar-v0": dict(episodes=700, gamma=0.99, lr=1e-3, eps_decay=20000, memory_size=50000, batch_size=128),
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1", choices=list(DEFAULTS))
    p.add_argument("--algo", default="dqn", choices=["dqn", "ddqn"])
    p.add_argument("--episodes", type=int)
    p.add_argument("--gamma", type=float)        # discount factor
    p.add_argument("--lr", type=float)           # NN learning rate
    p.add_argument("--eps_decay", type=float)    # epsilon decay (bigger = slower decay)
    p.add_argument("--memory_size", type=int)    # replay memory size
    p.add_argument("--batch_size", type=int)     # learning batch size
    p.add_argument("--eps_start", type=float, default=1.0)
    p.add_argument("--eps_end", type=float, default=0.01)
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--test_episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_video", action="store_true")
    p.add_argument("--project", default="CMPS458-A3-DQN")
    p.add_argument("--entity", default=None)        # W&B team/user, so both teammates log to one project
    p.add_argument("--group", default="baseline")  # e.g. baseline, hp-gamma, hp-lr (for filtering in W&B)
    p.add_argument("--name", default=None)         # run name shown in W&B
    args = vars(p.parse_args())
    for k, v in DEFAULTS[args["env"]].items():   # fill in env defaults
        if args[k] is None:
            args[k] = v
    return args


def to_tensor(obs, device):
    return torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)


def train(agent, env, cfg, device):
    t0 = time.time()
    for ep in range(cfg["episodes"]):
        obs, _ = env.reset(seed=cfg["seed"] + ep)
        state = to_tensor(obs, device)
        ep_reward, losses = 0.0, []
        for t in range(10_000):
            action = agent.select_action(state)
            obs, reward, terminated, truncated, _ = env.step(action.item())
            ep_reward += reward
            next_state = to_tensor(obs, device)
            # store `terminated` (not truncated) so time-limit cut-offs still bootstrap
            agent.memory.push(state, action, next_state,
                              torch.tensor([reward], device=device, dtype=torch.float32),
                              torch.tensor([float(terminated)], device=device))
            state = next_state
            loss = agent.optimize()
            if loss is not None:
                losses.append(loss)
            agent.soft_update_target()
            if terminated or truncated:
                break
        wandb.log({
            "train/episode": ep,
            "train/reward": ep_reward,
            "train/duration": t + 1,
            "train/epsilon": agent.epsilon(),
            "train/loss": float(np.mean(losses)) if losses else 0.0,
            "train/elapsed_sec": time.time() - t0,
        })
        if ep % 20 == 0:
            print(f"ep {ep:4d} | reward {ep_reward:7.1f} | eps {agent.epsilon():.3f}")
    train_time = time.time() - t0
    wandb.summary["train_time_sec"] = train_time
    return train_time


def test(agent, env, cfg, device):
    durations, rewards = [], []
    for i in range(cfg["test_episodes"]):
        obs, _ = env.reset(seed=10_000 + i)
        done, steps, total = False, 0, 0.0
        while not done:
            a = agent.select_action(to_tensor(obs, device), greedy=True)
            obs, r, term, trunc, _ = env.step(a.item())
            steps += 1
            total += r
            done = term or trunc
        durations.append(steps)
        rewards.append(total)
        wandb.log({"test/episode": i, "test/duration": steps, "test/reward": total})
    wandb.summary["test_mean_duration"] = float(np.mean(durations))
    wandb.summary["test_std_duration"] = float(np.std(durations))
    wandb.summary["test_mean_reward"] = float(np.mean(rewards))
    print(f"TEST: duration {np.mean(durations):.1f} ± {np.std(durations):.1f}, "
          f"reward {np.mean(rewards):.1f}")


def record(agent, cfg, device, run_name):
    folder = os.path.join("videos", run_name)
    env = RecordVideo(gym.make(cfg["env"], render_mode="rgb_array"), video_folder=folder,
                      episode_trigger=lambda e: True, name_prefix=cfg["env"])
    obs, _ = env.reset(seed=123)
    done = False
    while not done:
        a = agent.select_action(to_tensor(obs, device), greedy=True)
        obs, _, term, trunc, _ = env.step(a.item())
        done = term or trunc
    env.close()
    for f in os.listdir(folder):
        if f.endswith(".mp4"):
            wandb.log({"video": wandb.Video(os.path.join(folder, f), format="mp4")})


def main():
    cfg = get_args()
    run = wandb.init(project=cfg["project"], entity=cfg["entity"], config=cfg, group=cfg["group"],
                     name=cfg["name"] or f"{cfg['env']}-{cfg['algo']}-{cfg['group']}")
    cfg = dict(wandb.config)   # lets W&B sweeps override values
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = gym.make(cfg["env"])
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg, device)

    train(agent, env, cfg, device)
    os.makedirs("models", exist_ok=True)
    torch.save(agent.policy_net.state_dict(), f"models/{run.name}.pt")
    test(agent, env, cfg, device)
    env.close()
    if not cfg["no_video"]:
        record(agent, cfg, device, run.name)
    run.finish()


if __name__ == "__main__":
    main()