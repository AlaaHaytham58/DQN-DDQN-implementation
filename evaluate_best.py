"""Pick the best grid run per (env, algo), re-evaluate its checkpoint and record the best-model video.

Best-model rule (D5 in the A4 plan files): highest test_mean_reward over the 100 final test
episodes; ties go to the lower test_std_duration, then to the higher mean training reward over
the last 10% of episodes, then to the higher peak 20-episode training reward
(MountainCar runs often tie at -200 on everything else). Re-evaluation uses each run's own eval_seed, so the numbers must match
its results.json exactly (evaluation is deterministic).

  py evaluate_best.py --all
  py evaluate_best.py --env Acrobot-v1 --algo ppo --wandb
"""
import argparse
import csv
import importlib
import json
import shutil
import tempfile
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import wandb

from config import WANDB_ENTITY, WANDB_PROJECT
from evaluation import evaluate, record

LOADERS = {"a2c": ("a2c_agent", "load_a2c"), "ppo": ("ppo_agent", "load_ppo"), "sac": ("sac_agent", "load_sac")}
FIELDS = ["env", "algo", "gamma", "lr", "team_member", "run_id", "cells_found", "train_time_sec",
          "total_env_steps", "test_mean_reward", "test_std_reward", "test_mean_duration",
          "test_std_duration", "test_success_rate", "video"]


def load_runs(grid):
    runs = []
    for path in sorted(Path(grid).glob("*/results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        train = data["train"]
        tail = train[-max(1, len(train) // 10):]
        rewards = np.array([r["train/reward"] for r in train], dtype=float)
        peak = np.convolve(rewards, np.ones(20) / 20, "valid").max() if len(rewards) >= 20 else -np.inf
        runs.append(dict(folder=path.parent, config=data["config"], summary=data["summary"], peak_reward=float(peak),
                         late_reward=float(np.mean([r["train/reward"] for r in tail])) if tail else -np.inf))
    return runs


def pick_best(runs):
    return max(runs, key=lambda r: (r["summary"]["test_mean_reward"], -r["summary"]["test_std_duration"],
                                    r["late_reward"], r["peak_reward"]))


def evaluate_best(run, out_dir, log_wandb):
    cfg, folder = run["config"], run["folder"]
    module, name = LOADERS[cfg["algo"]]
    act = getattr(importlib.import_module(module), name)(folder / f"{cfg['algo']}.pt")
    with closing(gym.make(cfg["env"])) as env:
        tests, summary, traces = evaluate(env, act, cfg["test_episodes"], True, seed_start=cfg["eval_seed"])
    for key in ("test_mean_reward", "test_std_duration", "test_success_rate"):
        if not np.isclose(summary[key], run["summary"][key]):
            print(f"  WARNING {key}: re-evaluated {summary[key]} vs results.json {run['summary'][key]}")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg['env']}-{cfg['algo']}-best"
    video = out_dir / f"{stem}.mp4"
    with tempfile.TemporaryDirectory() as raw:
        shutil.copyfile(record(cfg["env"], act, raw), video)
    with (out_dir / f"{stem}-trajectories.json").open("w", encoding="utf-8") as f:
        json.dump(dict(run_id=cfg["run_id"], test=tests, trajectories=traces), f)

    if log_wandb:
        with wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY, group="best", job_type="best-eval",
                        name=f"best-{cfg['env']}-{cfg['algo']}-g{cfg['gamma']}-lr{cfg['lr']}",
                        config={**cfg, "phase": "best", "source_run_id": cfg["run_id"]}) as run_:
            run_.define_metric("test/episode")
            run_.define_metric("test/*", step_metric="test/episode")
            for row in tests:
                run_.log(row)
            run_.summary.update(summary)
            run_.log({"video": wandb.Video(str(video), format="mp4")})
    return summary, video


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", default="assignment4/grid")
    p.add_argument("--env")
    p.add_argument("--algo", choices=sorted(LOADERS))
    p.add_argument("--all", action="store_true")
    p.add_argument("--out", default="videos/assignment4")
    p.add_argument("--csv", default="results/a4_best.csv")
    p.add_argument("--wandb", action="store_true", help="Log each best model as a run in W&B group 'best'")
    a = p.parse_args()
    if not a.all and not (a.env and a.algo):
        p.error("Give --all, or both --env and --algo")

    groups = {}
    for run in load_runs(a.grid):
        groups.setdefault((run["config"]["env"], run["config"]["algo"]), []).append(run)
    wanted = sorted(groups) if a.all else [(a.env, a.algo)]
    rows = []
    for key in wanted:
        if key not in groups:
            print(f"{key}: no runs found in {a.grid}")
            continue
        runs = groups[key]
        if len(runs) < 9:
            print(f"{key}: only {len(runs)}/9 cells found (other laptop's runs not pulled yet?)")
        run = pick_best(runs)
        cfg = run["config"]
        print(f"{key}: best is gamma={cfg['gamma']} lr={cfg['lr']} ({cfg.get('team_member')}), "
              f"test {run['summary']['test_mean_reward']:.1f} +- {run['summary']['test_std_reward']:.1f}")
        summary, video = evaluate_best(run, Path(a.out), a.wandb)
        rows.append(dict(env=cfg["env"], algo=cfg["algo"], gamma=cfg["gamma"], lr=cfg["lr"],
                         team_member=cfg.get("team_member"), run_id=cfg["run_id"], cells_found=len(runs),
                         train_time_sec=run["summary"]["train_time_sec"],
                         total_env_steps=run["summary"]["total_env_steps"],
                         video=video.as_posix(), **{k: summary[k] for k in FIELDS if k in summary}))

    if rows:
        out = Path(a.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        old = []
        if out.exists():  # keep other pairs when evaluating one pair at a time
            with out.open(encoding="utf-8", newline="") as f:
                done = {(r["env"], r["algo"]) for r in rows}
                old = [r for r in csv.DictReader(f) if (r["env"], r["algo"]) not in done]
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            writer.writerows(sorted(old + rows, key=lambda r: (r["env"], r["algo"])))
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
