"""Shared Assignment 4 experiment lifecycle. Trainers own all learning updates."""
import json
import getpass
import random
from contextlib import closing, nullcontext
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import gymnasium as gym
import numpy as np
import torch
import wandb

from evaluation import evaluate, record
from config import WANDB_ENTITY, WANDB_PROJECT


def seed_everything(seed, env):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    env.action_space.seed(seed)
    return env.reset(seed=seed)[0]


def rollout_masks(terminated, truncated):
    """Multiply V(final_obs) by bootstrap, and next advantage by continuation."""
    return float(not terminated), float(not (terminated or truncated))


class Training:
    """One environment and history per run. Call reset after processing a boundary."""

    def __init__(self, env, cfg, run):
        self.env, self.cfg, self.run = env, cfg, run
        self.obs = seed_everything(cfg["seed"], env)
        self.n_obs = env.observation_space.shape[0]
        self.n_actions = int(env.action_space.n)
        self.rows, self.updates = [], []
        self.steps = self.duration = 0
        self.reward = 0.0
        self.start = perf_counter()

    @property
    def finished(self):
        limit = self.cfg["total_steps"]
        return len(self.rows) >= self.cfg["episodes"] or (limit is not None and self.steps >= limit)

    def reset(self):
        self.obs, _ = self.env.reset(seed=self.cfg["seed"] + len(self.rows))
        return self.obs

    def step(self, action):
        if self.finished:
            raise RuntimeError("Training budget exhausted")
        self.obs, reward, term, trunc, info = self.env.step(action)
        self.steps += 1
        limit = self.cfg["total_steps"]
        if limit and self.cfg.get("phase") == "preliminary" and (
                self.steps == 1000 or self.steps % 10000 == 0 or self.steps == limit):
            elapsed = perf_counter() - self.start
            remaining = elapsed * (limit - self.steps) / self.steps
            print(f"{self.steps}/{limit} steps ({self.steps/limit:.1%}), "
                  f"{elapsed/60:.1f} min elapsed, training ETA {remaining/60:.1f} min", flush=True)
        self.duration += 1
        self.reward += float(reward)
        if term or trunc:
            row = {"train/episode": len(self.rows), "train/reward": self.reward,
                   "train/duration": self.duration, "train/total_steps": self.steps,
                   "train/elapsed_sec": perf_counter() - self.start,
                   "train/terminated": bool(term), "train/truncated": bool(trunc)}
            self.rows.append(row)
            if self.run is not None:
                self.run.log(row)
            self.duration, self.reward = 0, 0.0
        # Return the final observation before reset, including on time limits.
        return self.obs, reward, term, trunc, info

    def log_update(self, **metrics):
        row = {f"train/{key}": float(value) for key, value in metrics.items()}
        row["train/total_steps"] = self.steps
        self.updates.append(row)
        if self.run is not None:
            self.run.log(row)


def run_experiment(cfg, trainer=None):
    """trainer(training, device, folder) returns a deterministic-capable action callback."""
    if trainer is None and cfg["algo"] == "a2c":
        from a2c_agent import train_a2c
        trainer = train_a2c
    if trainer is None and cfg["algo"] == "ppo":
        from ppo_agent import train_ppo
        trainer = train_ppo
    if trainer is None and cfg["algo"] == "sac":
        from sac_agent import train_sac
        trainer = train_sac
    if trainer is None:
        raise SystemExit(f"{cfg['algo']} training is not implemented yet")
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    run_id = f"{cfg['env']}-{cfg['algo']}-g{cfg['gamma']}-lr{cfg['lr']}-s{cfg['seed']}-{uuid4().hex}"
    folder = Path(cfg["output_dir"]) / run_id
    folder.mkdir(parents=True, exist_ok=False)
    cfg = {**cfg, "device": device, "run_id": run_id,
           "team_member": cfg.get("team_member") or getpass.getuser()}
    tracking = nullcontext(None)
    if cfg["wandb_mode"] != "disabled":
        tracking = wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY, mode=cfg["wandb_mode"],
                              group=cfg["phase"], name=cfg["name"] or run_id,
                              config=cfg, dir=str(folder.resolve()))
    with tracking as run:
        if run is not None:
            run.define_metric("train/total_steps")
            run.define_metric("train/*", step_metric="train/total_steps")
            run.define_metric("test/episode")
            run.define_metric("test/*", step_metric="test/episode")
            if cfg["wandb_mode"] == "online":
                print(f"W&B run {run.entity}/{run.project}/{run.id}", flush=True)
        with closing(gym.make(cfg["env"])) as env:
            training = Training(env, cfg, run)
            act = trainer(training, torch.device(device), folder)
            elapsed = perf_counter() - training.start
            tests, summary, traces = evaluate(env, act, cfg["test_episodes"], cfg["diagnostics"],
                                              seed_start=cfg["eval_seed"])
        summary.update(train_time_sec=elapsed, total_env_steps=training.steps)
        history = dict(config=cfg, summary=summary, train=training.rows,
                       updates=training.updates, test=tests)
        with (folder / "results.json").open("x", encoding="utf-8") as f:
            json.dump(history, f)
        if traces:
            with (folder / "trajectories.json").open("x", encoding="utf-8") as f:
                json.dump(traces, f)
        if run is not None:
            for row in tests:
                run.log(row)
            run.summary.update(summary)
        if not cfg["no_video"]:
            video = record(cfg["env"], act, folder)
            if run is not None:
                run.log({"video": wandb.Video(str(video), format="mp4")})
    return folder
