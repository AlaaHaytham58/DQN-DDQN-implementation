"""Download all runs of the W&B project into CSV files (for analysis / the report).

Creates:
  results_summary.csv  -> one row per run: name, group, env, algo, hyperparameters,
                          train_time_sec, test_mean_reward, test_mean_duration, test_std_duration
  results_train.csv    -> per-episode training curves (reward, duration, epsilon, loss, time)
  results_test.csv     -> the 100 test episodes of every run (duration, reward)

Usage:
  python export_results.py --entity alaa-abdelaziz04-cairo-university
"""
import argparse
import csv

import wandb

CONFIG_KEYS = ["env", "algo", "episodes", "gamma", "lr", "eps_decay", "memory_size", "batch_size"]
SUMMARY_KEYS = ["train_time_sec", "test_mean_reward", "test_mean_duration", "test_std_duration"]
TRAIN_KEYS = ["train/episode", "train/reward", "train/duration", "train/epsilon", "train/loss",
              "train/elapsed_sec"]
TEST_KEYS = ["test/episode", "test/duration", "test/reward"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entity", required=True)
    p.add_argument("--project", default="CMPS458-A3-DQN")
    p.add_argument("--base_url", default=None,
                   help="only if needed, e.g. https://api.forge.coreweave.com")
    a = p.parse_args()

    api = wandb.Api(overrides={"base_url": a.base_url} if a.base_url else {}, timeout=60)
    runs = list(api.runs(f"{a.entity}/{a.project}"))
    print(f"Found {len(runs)} runs")

    with open("results_summary.csv", "w", newline="", encoding="utf-8") as fs, \
         open("results_train.csv", "w", newline="", encoding="utf-8") as ft, \
         open("results_test.csv", "w", newline="", encoding="utf-8") as fe:
        ws, wt, we = csv.writer(fs), csv.writer(ft), csv.writer(fe)
        ws.writerow(["run", "state", "group"] + CONFIG_KEYS + SUMMARY_KEYS)
        wt.writerow(["run"] + TRAIN_KEYS)
        we.writerow(["run"] + TEST_KEYS)

        for i, r in enumerate(runs, 1):
            print(f"({i}/{len(runs)}) {r.name} [{r.state}]")
            ws.writerow([r.name, r.state, r.group] + [r.config.get(k) for k in CONFIG_KEYS]
                        + [r.summary.get(k) for k in SUMMARY_KEYS])
            for row in r.scan_history(keys=TRAIN_KEYS):
                wt.writerow([r.name] + [row.get(k) for k in TRAIN_KEYS])
            for row in r.scan_history(keys=TEST_KEYS):
                we.writerow([r.name] + [row.get(k) for k in TEST_KEYS])

    print("Saved results_summary.csv, results_train.csv, results_test.csv")


if __name__ == "__main__":
    main()