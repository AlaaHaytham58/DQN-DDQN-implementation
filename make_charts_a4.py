"""Report figures and numbers for Assignment 4 from the local run folders.

Reads assignment4/grid/*/results.json (Assignment 4) and results_*.csv / results/*.json (Assignment 3),
writes PNG figures to charts/a4/ and every number the report quotes to charts/a4/report_data.json.

  py make_charts_a4.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from evaluate_best import load_runs, pick_best

ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
ALGOS = ["ppo", "sac", "a2c"]
LABEL = {"ppo": "PPO", "sac": "SAC", "a2c": "A2C", "ddqn": "DDQN (A3 best)"}
# Validated categorical slots 1-3 in fixed order; the A3 reference is neutral gray.
COLOR = {"ppo": "#257de0", "sac": "#f47230", "a2c": "#00b894", "ddqn": "#7a7a7a"}
GAMMAS, LRS = [0.5, 0.7, 0.9], [1e-3, 1e-4, 1e-5]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
OUT = Path("charts/a4")

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight",
})


def smooth(values, window=20):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    head = np.cumsum(values[:window - 1]) / np.arange(1, window)
    return np.concatenate([head, np.convolve(values, kernel, mode="valid")])


def a3_best_ddqn():
    """Best Assignment 3 DDQN run per env (highest test reward, then lower std, baseline first on ties)."""
    summary = {}
    with open("results_summary.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["algo"] == "ddqn":
                summary[r["run"]] = dict(env=r["env"], gamma=float(r["gamma"]), lr=float(r["lr"]),
                                         train_time_sec=float(r["train_time_sec"]),
                                         test_mean_reward=float(r["test_mean_reward"]),
                                         test_mean_duration=float(r["test_mean_duration"]),
                                         test_std_duration=float(r["test_std_duration"]))
    tests, trains = {}, {}
    with open("results_test.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["test/duration"]:
                tests.setdefault(r["run"], []).append(float(r["test/duration"]))
    with open("results_train.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["train/reward"]:
                trains.setdefault(r["run"], []).append((float(r["train/reward"]), float(r["train/duration"])))
    for path in Path("results").glob("MountainCar-v0-ddqn-*.json"):
        d = json.loads(path.read_text(encoding="utf-8"))
        c, s = d["config"], d["summary"]
        summary[path.stem] = dict(env=c["env"], gamma=c["gamma"], lr=c["lr"], train_time_sec=s["train_time_sec"],
                                  test_mean_reward=s["test_mean_reward"], test_mean_duration=s["test_mean_duration"],
                                  test_std_duration=s["test_std_duration"])
        tests[path.stem] = [float(r["test/duration"]) for r in d["test"]]
        trains[path.stem] = [(float(r["train/reward"]), float(r["train/duration"])) for r in d["train"]]
    best = {}
    for env in ENVS:
        names = [n for n, s in summary.items() if s["env"] == env]
        name = max(names, key=lambda n: (summary[n]["test_mean_reward"], -summary[n]["test_std_duration"],
                                         n.endswith("baseline")))
        durations = tests[name]
        success = [d < 500 if env == "Acrobot-v1" else d < 200 if env == "MountainCar-v0" else d >= 500
                   for d in durations]
        rewards, lengths = zip(*trains[name])
        best[env] = dict(run=name, **summary[name], test_durations=durations,
                         test_success_rate=float(np.mean(success)), train_rewards=list(rewards),
                         train_steps=np.cumsum(lengths).tolist())
    return best


def load_grid():
    runs = load_runs("assignment4/grid")
    data = {}
    for run in runs:
        c = run["config"]
        res = json.loads((run["folder"] / "results.json").read_text(encoding="utf-8"))
        run["train"], run["test"] = res["train"], res["test"]
        data.setdefault((c["env"], c["algo"]), []).append(run)
    return data


def cell_value(runs, gamma, lr, key):
    for r in runs:
        if r["config"]["gamma"] == gamma and r["config"]["lr"] == lr:
            return r["summary"][key]
    return None


def fig_train_reward(env, best, ddqn):
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    for algo in ALGOS:
        if algo not in best:
            continue
        tr = best[algo]["train"]
        ax.plot([r["train/total_steps"] for r in tr], smooth([r["train/reward"] for r in tr]),
                color=COLOR[algo], lw=2, label=f"{LABEL[algo]} (γ {best[algo]['config']['gamma']}, lr {best[algo]['config']['lr']:g})")
    ax.plot(ddqn["train_steps"], smooth(ddqn["train_rewards"]), color=COLOR["ddqn"], lw=1.6, ls="--",
            label=f"DDQN, A3 best (γ {ddqn['gamma']}, lr {ddqn['lr']:g})")
    ax.set_xlabel("Environment steps")
    ax.set_ylabel("Training reward (20-episode mean)")
    ax.set_title(f"{env}: training reward of the best run per algorithm", loc="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.legend(loc="best", fontsize=8)
    path = OUT / f"train_reward_{env.split('-')[0].lower()}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_test_duration(env, best, ddqn):
    fig, (ax, box) = plt.subplots(1, 2, figsize=(6.5, 3.0), gridspec_kw=dict(width_ratios=[3, 1.3]))
    series = [(algo, [r["test/duration"] for r in best[algo]["test"]]) for algo in ALGOS if algo in best]
    series.append(("ddqn", ddqn["test_durations"]))
    for key, durations in series:
        ax.plot(range(len(durations)), durations, color=COLOR[key], lw=1.4,
                ls="--" if key == "ddqn" else "-", label=LABEL[key])
    # Constant series hide each other; name them on the line.
    flat = {}
    for key, durations in series:
        if min(durations) == max(durations):
            flat.setdefault(durations[0], []).append(LABEL[key].split(" ")[0])
    for value, names in flat.items():
        ax.annotate(f"{', '.join(names)}: {value:.0f} in every episode", (50, value), xytext=(0, -4),
                    textcoords="offset points", ha="center", va="top", fontsize=7.5, color=TEXT,
                    bbox=dict(boxstyle="square,pad=.15", fc="white", ec="none"))
    ax.set_xlabel("Test episode")
    ax.set_ylabel("Episode duration (steps)")
    better = "higher is better" if env == "CartPole-v1" else "lower is better"
    fig.suptitle(f"{env}: duration of each of the 100 test episodes ({better})", fontsize=10,
                 fontweight="bold", color=TEXT, x=.02, ha="left")
    ax.legend(fontsize=7.5, ncol=len(series), loc="upper center", bbox_to_anchor=(.62, -.27))
    parts = box.boxplot([d for _, d in series], patch_artist=True, widths=.55,
                        medianprops=dict(color=TEXT, lw=1.2), whiskerprops=dict(color=MUTED),
                        capprops=dict(color=MUTED), flierprops=dict(marker="o", ms=3, mec=MUTED))
    for patch, (key, _) in zip(parts["boxes"], series):
        patch.set(facecolor=COLOR[key], alpha=.55, edgecolor=COLOR[key])
    box.set_xticks(range(1, len(series) + 1), [LABEL[k].split(" ")[0] for k, _ in series], fontsize=8)
    box.set_title("Spread", loc="left")
    box.set_ylim(ax.get_ylim())
    fig.tight_layout(rect=(0, 0, 1, .95))
    path = OUT / f"test_duration_{env.split('-')[0].lower()}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_heatmaps(grid):
    fig, axes = plt.subplots(3, 3, figsize=(6.5, 6.6))
    for i, env in enumerate(ENVS):
        values = [cell_value(grid.get((env, a), []), g, lr, "test_mean_reward") for a in ALGOS
                  for g in GAMMAS for lr in LRS]
        values = [v for v in values if v is not None]
        lo, hi = (min(values), max(values)) if values else (0, 1)
        for j, algo in enumerate(ALGOS):
            ax = axes[i, j]
            m = np.full((3, 3), np.nan)
            for gi, g in enumerate(GAMMAS):
                for li, lr in enumerate(LRS):
                    v = cell_value(grid.get((env, algo), []), g, lr, "test_mean_reward")
                    m[gi, li] = np.nan if v is None else v
            norm = (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)
            ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
            for gi in range(3):
                for li in range(3):
                    v = m[gi, li]
                    label = "—" if np.isnan(v) else f"{v:.0f}"
                    dark = not np.isnan(v) and norm[gi, li] > .55
                    ax.text(li, gi, label, ha="center", va="center", fontsize=8,
                            color="#ffffff" if dark else TEXT)
            ax.set_xticks(range(3), ["1e-3", "1e-4", "1e-5"], fontsize=7.5)
            ax.set_yticks(range(3), ["0.5", "0.7", "0.9"], fontsize=7.5)
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(LABEL[algo], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{env}\nγ", fontsize=8.5)
            if i == 2:
                ax.set_xlabel("learning rate", fontsize=8.5)
    fig.suptitle("Mean test reward over 100 episodes for every γ × learning-rate cell (darker is better)",
                 fontsize=9.5, color=TEXT, x=.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .97))
    path = OUT / "hyperparameter_heatmaps.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_train_time(grid, ddqn):
    fig, ax = plt.subplots(figsize=(6.5, 2.9))
    width = .22
    for j, algo in enumerate(ALGOS):
        means, lows, highs = [], [], []
        for env in ENVS:
            t = [r["summary"]["train_time_sec"] / 60 for r in grid.get((env, algo), [])]
            means.append(np.mean(t) if t else 0)
            lows.append(min(t) if t else 0)
            highs.append(max(t) if t else 0)
        x = np.arange(3) + (j - 1) * width
        ax.bar(x, means, width - .03, color=COLOR[algo], label=LABEL[algo], zorder=2)
        ax.vlines(x, lows, highs, color=TEXT, lw=1, zorder=3)
        for xi, m in zip(x, means):
            if m:
                ax.text(xi, m, f"{m:.0f}", ha="center", va="bottom", fontsize=7.5, color=TEXT,
                        bbox=dict(boxstyle="square,pad=.1", fc="white", ec="none"), zorder=4)
    ax.set_xticks(range(3), [f"{e}\n({b // 1000}k steps)" for e, b in
                             zip(ENVS, (200_000, 300_000, 500_000))])
    ax.set_ylabel("Training time (minutes)")
    ax.set_title("Training time per run: mean over the 9 grid cells, line = min–max", loc="left")
    ax.legend(ncol=3, fontsize=8, loc="upper left")
    path = OUT / "train_time.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_success(best_all, ddqn):
    fig, ax = plt.subplots(figsize=(6.5, 2.7))
    keys = ALGOS + ["ddqn"]
    width = .19
    for j, key in enumerate(keys):
        vals = []
        for env in ENVS:
            if key == "ddqn":
                vals.append(100 * ddqn[env]["test_success_rate"])
            else:
                b = best_all.get(env, {}).get(key)
                vals.append(100 * b["summary"]["test_success_rate"] if b else 0)
        x = np.arange(3) + (j - 1.5) * width
        ax.bar(x, vals, width - .03, color=COLOR[key], label=LABEL[key], zorder=2,
               hatch="///" if key == "ddqn" else None, edgecolor="white" if key == "ddqn" else None)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(range(3), ENVS)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Test success rate (%)")
    ax.set_title("Success rate of the best model per algorithm, 100 test episodes", loc="left")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.12))
    path = OUT / "success_rate.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_test_reward(best_all, ddqn):
    """Mean test reward +- std of the best model per algorithm; one panel per env (different scales)."""
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.7))
    keys = ALGOS + ["ddqn"]
    for ax, env in zip(axes, ENVS):
        for i, key in enumerate(keys):
            if key == "ddqn":
                # Reward is +-duration (plus a constant), so its std equals the duration std.
                mean, std = ddqn[env]["test_mean_reward"], ddqn[env]["test_std_duration"]
            elif key in best_all.get(env, {}):
                s = best_all[env][key]["summary"]
                mean, std = s["test_mean_reward"], s["test_std_reward"]
            else:
                continue
            ax.bar(i, mean, .7, color=COLOR[key], zorder=2, hatch="///" if key == "ddqn" else None,
                   edgecolor="white" if key == "ddqn" else None)
            ax.errorbar(i, mean, yerr=std, color=TEXT, lw=1, capsize=3, zorder=3)
            ax.text(i, mean / 2, f"{mean:.0f}", ha="center", va="center", fontsize=7, color=TEXT,
                    bbox=dict(boxstyle="square,pad=.15", fc="white", ec="none"), zorder=4)
        ax.axhline(0, color="#bdbdbd", lw=.8, zorder=1)
        ax.set_xticks(range(len(keys)), ["PPO", "SAC", "A2C", "DDQN"], fontsize=7.5)
        ax.set_title(env, loc="left", fontsize=9)
    axes[0].set_ylabel("Mean test reward ± std")
    fig.suptitle("Test reward of the best model per algorithm, 100 episodes (higher is better; DDQN = A3 best)",
                 fontsize=9.5, color=TEXT, x=.02, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, .93))
    path = OUT / "test_reward.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_stability(grid):
    """Std of test duration of every grid cell; hollow markers fail every test, so their std means nothing."""
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.9), sharey=False)
    offsets = {(g, lr): (gi * 3 + li - 4) * .06 for gi, g in enumerate(GAMMAS) for li, lr in enumerate(LRS)}
    for ax, env in zip(axes, ENVS):
        for i, algo in enumerate(ALGOS):
            for r in grid.get((env, algo), []):
                c, s = r["config"], r["summary"]
                ok = s["test_success_rate"] > 0
                ax.plot(i + offsets[(c["gamma"], c["lr"])], s["test_std_duration"], "o", ms=6,
                        mfc=COLOR[algo] if ok else "white", mec=COLOR[algo], mew=1.5, zorder=3)
        ax.set_xticks(range(3), [LABEL[a] for a in ALGOS], fontsize=8)
        ax.set_xlim(-.6, 2.6)
        top = max([r["summary"]["test_std_duration"] for a in ALGOS for r in grid.get((env, a), [])] + [10])
        ax.set_ylim(-.06 * top, 1.1 * top)
        ax.set_title(env, loc="left", fontsize=9)
    axes[0].set_ylabel("Std of test duration (steps)")
    handles = [matplotlib.lines.Line2D([], [], ls="", marker="o", ms=6, mfc=MUTED, mec=MUTED, label="succeeds in ≥ 1 test"),
               matplotlib.lines.Line2D([], [], ls="", marker="o", ms=6, mfc="white", mec=MUTED, mew=1.5,
                                       label="fails every test (std 0 = always fails)")]
    fig.legend(handles=handles, ncol=2, fontsize=8, loc="lower center", bbox_to_anchor=(.5, -.04))
    fig.suptitle("Spread of the 100 test durations for every trained grid cell (one dot per γ × lr cell)",
                 fontsize=9.5, color=TEXT, x=.02, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, .06, 1, .93))
    path = OUT / "stability.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    grid = load_grid()
    ddqn = a3_best_ddqn()
    best_all, report = {}, {"cells": {}, "best": {}, "ddqn": {}, "figures": {}}
    for env in ENVS:
        best_all[env] = {a: pick_best(grid[(env, a)]) for a in ALGOS if grid.get((env, a))}
        if best_all[env]:
            report["figures"][f"train_reward_{env}"] = str(fig_train_reward(env, best_all[env], ddqn[env]))
            report["figures"][f"test_duration_{env}"] = str(fig_test_duration(env, best_all[env], ddqn[env]))
        d = ddqn[env]
        report["ddqn"][env] = {k: d[k] for k in ("run", "gamma", "lr", "train_time_sec", "test_mean_reward",
                                                 "test_mean_duration", "test_std_duration", "test_success_rate")}
        report["ddqn"][env]["test_min_duration"] = min(d["test_durations"])
        report["ddqn"][env]["test_max_duration"] = max(d["test_durations"])
    report["figures"]["heatmaps"] = str(fig_heatmaps(grid))
    report["figures"]["train_time"] = str(fig_train_time(grid, ddqn))
    report["figures"]["success"] = str(fig_success(best_all, ddqn))
    report["figures"]["test_reward"] = str(fig_test_reward(best_all, ddqn))
    report["figures"]["stability"] = str(fig_stability(grid))
    for (env, algo), runs in grid.items():
        for r in runs:
            c, s, tr = r["config"], r["summary"], r["train"]
            tail = tr[-max(1, len(tr) // 10):]
            report["cells"].setdefault(f"{env}|{algo}", []).append(dict(
                gamma=c["gamma"], lr=c["lr"], run_id=c["run_id"], member=c.get("team_member"),
                train_time_sec=s["train_time_sec"], total_env_steps=s["total_env_steps"], episodes=len(tr),
                late_train_reward=float(np.mean([x["train/reward"] for x in tail])) if tail else None,
                peak_train_reward=float(max(smooth([x["train/reward"] for x in tr]))) if tr else None,
                **{k: s[k] for k in s if k.startswith("test_")}))
    for env, algos in best_all.items():
        for algo, r in algos.items():
            report["best"][f"{env}|{algo}"] = dict(gamma=r["config"]["gamma"], lr=r["config"]["lr"],
                                                   run_id=r["config"]["run_id"], **r["summary"])
    (OUT / "report_data.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{sum(len(v) for v in grid.values())} grid runs; figures and report_data.json in {OUT}")


if __name__ == "__main__":
    main()
