"""Extra experiment (outside the assignment grid): SAC with gamma = 0.99.

Re-tests the saved SAC checkpoints of assignment4/sac_sanity on the official 100 test seeds
(10000-10099) and compares them with the best SAC model of the grid (gamma <= 0.9).

  py evaluate_gamma099.py
"""
import csv
import json
import shutil
import tempfile
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_best import load_runs, pick_best
from evaluation import evaluate, record
from sac_agent import load_sac

ENVS = ("CartPole-v1", "Acrobot-v1")
VIDEOS = Path("videos/assignment4/extra-gamma0.99")


def main():
    grid = load_runs("assignment4/grid")
    extra = load_runs("assignment4/sac_sanity")
    VIDEOS.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, env in zip(axes, ENVS):
        best = pick_best([r for r in grid if r["config"]["env"] == env and r["config"]["algo"] == "sac"])
        run = next(r for r in extra if r["config"]["env"] == env and r["config"]["gamma"] == 0.99)
        act = load_sac(run["folder"] / "sac.pt")
        with closing(gym.make(env)) as e:
            tests, summary, _ = evaluate(e, act, 100, seed_start=10_000)
        with tempfile.TemporaryDirectory() as raw:
            shutil.copyfile(record(env, act, raw), VIDEOS / f"{env}-sac-gamma0.99.mp4")
        old = json.loads((best["folder"] / "results.json").read_text(encoding="utf-8"))["test"]
        for name, r, s in (("grid best", best, best["summary"]), ("extra gamma 0.99", run, summary)):
            c = r["config"]
            rows.append(dict(experiment=name, env=env, algo="sac", gamma=c["gamma"], lr=c["lr"],
                             total_steps=c["total_steps"], test_mean_reward=round(s["test_mean_reward"], 2),
                             test_std_reward=round(s["test_std_reward"], 2), test_success_rate=s["test_success_rate"]))
        ax.plot([t["test/duration"] for t in old], color="#f47230", lw=1.4,
                label=f"Grid best (γ = {best['config']['gamma']})")
        ax.plot([t["test/duration"] for t in tests], color="#1b64be", lw=1.8, label="Extra run (γ = 0.99)")
        ax.set(title=f"{env} ({'higher' if env[0] == 'C' else 'lower'} is better)", xlabel="Test episode",
               ylabel="Episode duration (steps)", ylim=(0, 525))
        ax.grid(color="#e6e6e6", lw=.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="center right" if env[0] == "A" else "lower right")
    fig.tight_layout()
    fig.savefig("charts/a4/sac_gamma099.png", dpi=200)
    with open("results/a4_sac_gamma099.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
