"""Export every Assignment 4 grid run to CSV for charts and the A3-vs-A4 comparison.

  py export_a4.py                      # reads assignment4/grid, writes results/a4_runs.csv and a4_test_episodes.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

RUN_FIELDS = ["run_id", "member", "env", "algo", "gamma", "lr", "seed", "total_env_steps", "episodes",
              "train_time_sec", "test_mean_reward", "test_std_reward", "test_mean_duration",
              "test_std_duration", "test_success_rate", "last10pct_train_reward"]
EPISODE_FIELDS = ["run_id", "env", "algo", "gamma", "lr", "episode", "duration", "reward", "success"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", default="assignment4/grid")
    p.add_argument("--out", default="results")
    a = p.parse_args()
    runs, episodes = [], []
    for path in sorted(Path(a.grid).glob("*/results.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        c, s, train = d["config"], d["summary"], d["train"]
        tail = train[-max(1, len(train) // 10):]
        runs.append(dict(run_id=c["run_id"], member=c.get("team_member"), env=c["env"], algo=c["algo"],
                         gamma=c["gamma"], lr=c["lr"], seed=c["seed"], episodes=len(train),
                         last10pct_train_reward=float(np.mean([r["train/reward"] for r in tail])) if tail else "",
                         **{k: s[k] for k in RUN_FIELDS if k in s}))
        for r in d["test"]:
            episodes.append(dict(run_id=c["run_id"], env=c["env"], algo=c["algo"], gamma=c["gamma"], lr=c["lr"],
                                 episode=r["test/episode"], duration=r["test/duration"],
                                 reward=r["test/reward"], success=r["test/success"]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in (("a4_runs.csv", RUN_FIELDS, runs), ("a4_test_episodes.csv", EPISODE_FIELDS, episodes)):
        with (out / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: tuple(str(r[k]) for k in ("env", "algo", "gamma", "lr"))))
    print(f"{len(runs)} runs -> {out / 'a4_runs.csv'}, {len(episodes)} test episodes -> {out / 'a4_test_episodes.csv'}")


if __name__ == "__main__":
    main()
