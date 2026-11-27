"""Hyperparameter study: change ONE hyperparameter at a time, keep the rest at the defaults.

Each run is logged to W&B with group = "hp-<param>", so in the report you can show
e.g. all "hp-gamma" runs of CartPole on one chart.

Usage (Windows / any OS):
  python run_hparams.py --env CartPole-v1 --entity alaa-abdelaziz04-cairo-university
  python run_hparams.py --env Acrobot-v1 --entity ... --only gamma lr      # just some params
  python run_hparams.py --env CartPole-v1 --entity ... --dry_run           # print commands only
"""
import argparse
import subprocess
import sys

from train import DEFAULTS

# Two alternative values per hyperparameter (the default value is your baseline run).
VARIATIONS = {
    "CartPole-v1": {
        "gamma":       [0.9, 0.95],
        "lr":          [1e-4, 1e-3],
        "eps_decay":   [1000, 10000],
        "memory_size": [1000, 50000],
        "batch_size":  [32, 64],
    },
    "Acrobot-v1": {
        "gamma":       [0.9, 0.95],
        "lr":          [1e-4, 3e-4],
        "eps_decay":   [1000, 20000],
        "memory_size": [5000, 100000],
        "batch_size":  [32, 64],
    },
    "MountainCar-v0": {
        "gamma":       [0.95, 0.999],
        "lr":          [3e-4, 3e-3],
        "eps_decay":   [5000, 50000],
        "memory_size": [10000, 100000],
        "batch_size":  [32, 64],
    },
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=list(VARIATIONS))
    p.add_argument("--algo", default="ddqn", choices=["dqn", "ddqn"])
    p.add_argument("--entity", default=None)
    p.add_argument("--only", nargs="*", help="subset of params, e.g. --only gamma lr")
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args()

    params = a.only or list(VARIATIONS[a.env])
    for param in params:
        for value in VARIATIONS[a.env][param]:
            name = f"{a.env}-{a.algo}-{param}={value}"
            cmd = [sys.executable, "train.py", "--env", a.env, "--algo", a.algo,
                   f"--{param}", str(value), "--group", f"hp-{param}", "--name", name, "--no_video"]
            if a.entity:
                cmd += ["--entity", a.entity]
            print("\n>>>", name, f"(default {param} = {DEFAULTS[a.env][param]})")
            if not a.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()