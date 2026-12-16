"""Train DQN/DDQN on a Gymnasium env, log to W&B, test 100 episodes, record a video.

Examples:
  python train.py --env CartPole-v1 --algo dqn
  python train.py --env CartPole-v1 --algo ddqn --lr 5e-4 --gamma 0.98
  python train.py --env MountainCar-v0 --algo ddqn --episodes 800
"""
import argparse
import json
import os
import time

import gymnasium as gym
import numpy as np
import torch
import wandb
from gymnasium.wrappers import RecordVideo

from dqn_agent import DQNAgent
from config import ACTOR_CRITIC, DEFAULTS, actor_args


def get_args(argv=None):
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--algo")
    if probe.parse_known_args(argv)[0].algo in ACTOR_CRITIC:
        return actor_args(argv)
    p = argparse.ArgumentParser(epilog="Assignment 4 options: --algo {a2c,ppo,sac} --help")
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
    p.add_argument("--threads", type=int, default=0)  # torch CPU threads (0 = PyTorch default); 1 lets several runs share a CPU fairly
    args = vars(p.parse_args(argv))
    for k, v in DEFAULTS[args["env"]].items():   # fill in env defaults
        if args[k] is None:
            args[k] = v
    return args


def to_tensor(obs, device):
    return torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)


# Local copy of everything that is sent to W&B, saved to results/<run>.json at the end.
# This way the report tables/figures can be rebuilt even when W&B is offline or not synced yet.
HISTORY = {"train": [], "test": []}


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
        row = {
            "train/episode": ep,
            "train/reward": ep_reward,
            "train/duration": t + 1,
            "train/epsilon": agent.epsilon(),
            "train/loss": float(np.mean(losses)) if losses else 0.0,
            "train/elapsed_sec": time.time() - t0,
        }
        wandb.log(row)
        HISTORY["train"].append(row)  # local copy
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
        row = {"test/episode": i, "test/duration": steps, "test/reward": total}
        wandb.log(row)
        HISTORY["test"].append(row)  # local copy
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
    if cfg["algo"] in ACTOR_CRITIC:
        from experiment import run_experiment
        folder = run_experiment(cfg)
        print(f"Results saved in {folder}")
        return folder

    run = wandb.init(project=cfg["project"], entity=cfg["entity"], config=cfg, group=cfg["group"],
                     name=cfg["name"] or f"{cfg['env']}-{cfg['algo']}-{cfg['group']}")
    cfg = dict(wandb.config)   # lets W&B sweeps override values
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    if cfg.get("threads"):
        torch.set_num_threads(cfg["threads"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = gym.make(cfg["env"])
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, cfg, device)

    train(agent, env, cfg, device)
    os.makedirs("models", exist_ok=True)
    torch.save(agent.policy_net.state_dict(), f"models/{run.name}.pt")
    test(agent, env, cfg, device)
    env.close()
    # Save the local results file (config + summary + full train/test history).
    # Done BEFORE the video so a rendering problem can never lose the results.
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", f"{run.name}.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "summary": {k: wandb.summary[k] for k in
                   ["train_time_sec", "test_mean_duration", "test_std_duration", "test_mean_reward"]},
                   **HISTORY}, f)
    if not cfg["no_video"]:
        try:
            record(agent, cfg, device, run.name)
        except Exception as e:  # e.g. pygame/moviepy missing: keep the run, just skip the video
            print(f"Video recording failed ({e}); the model can be re-recorded later.")
    run.finish()


if __name__ == "__main__":
    main()
