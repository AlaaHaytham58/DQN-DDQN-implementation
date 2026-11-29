"""Run a list of experiments one after another (or N at a time with --workers N).

- If a run crashes, it is logged and the next run still starts.
- Progress is written to tonight_log.txt (open it in the morning).

Usage:
  python run_tonight.py --entity alaa-abdelaziz04-cairo-university
  python run_tonight.py --entity ... --envs MountainCar-v0           # e.g. for your teammate
  python run_tonight.py --entity ... --envs Acrobot-v1 --skip_baselines
  python run_tonight.py --entity ... --dry_run                       # just print the plan
  python run_tonight.py --envs MountainCar-v0 --skip_baselines --workers 2   # 2 runs at once
    (with --workers > 1 every run uses 1 CPU thread so the runs do not fight over cores;
     use at most as many workers as CPU cores)
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Lock

from run_hparams import VARIATIONS


def build_plan(envs, skip_baselines_for):
    plan = []
    for env in envs:
        if env not in skip_baselines_for:
            for algo in ["dqn", "ddqn"]:
                plan.append((f"{env}-{algo}-baseline",
                             ["--env", env, "--algo", algo, "--group", "baseline",
                              "--name", f"{env}-{algo}-baseline"]))
        for param, values in VARIATIONS[env].items():
            for v in values:
                name = f"{env}-ddqn-{param}={v}"
                plan.append((name, ["--env", env, "--algo", "ddqn", f"--{param}", str(v),
                                    "--group", f"hp-{param}", "--name", name, "--no_video"]))
    return plan


_log_lock = Lock()  # several worker threads may write to the log at the same time


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with _log_lock:
        print(line, flush=True)
        with open("tonight_log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entity", default=None)
    p.add_argument("--envs", nargs="+", default=["CartPole-v1", "Acrobot-v1"])
    p.add_argument("--skip_baselines", nargs="*", default=["CartPole-v1"],
                   help="envs whose baselines are already done (default: CartPole-v1)")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="how many runs to train at the same time")
    a = p.parse_args()

    plan = build_plan(a.envs, a.skip_baselines)
    log(f"=== Starting {len(plan)} runs ===")
    results = {}  # run name -> True (ok) / False (failed)

    def run_one(job):
        i, (name, args) = job
        cmd = [sys.executable, "train.py", *args]
        if a.entity:
            cmd += ["--entity", a.entity]
        if a.workers > 1:
            cmd += ["--threads", "1"]  # one CPU thread per run when running in parallel
        log(f"({i}/{len(plan)}) START {name}")
        if a.dry_run:
            return
        t0 = time.time()
        # each run's console output goes to logs/<run>.log so parallel runs do not mix their prints
        os.makedirs("logs", exist_ok=True)
        with open(os.path.join("logs", f"{name}.log"), "w", encoding="utf-8") as out:
            result = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60
        results[name] = result.returncode == 0
        if result.returncode == 0:
            log(f"({i}/{len(plan)}) DONE  {name}  [{mins:.1f} min]")
        else:
            log(f"({i}/{len(plan)}) FAILED {name} (exit code {result.returncode}) [{mins:.1f} min]")

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(run_one, enumerate(plan, 1)))
    ok = sum(results.values())
    failed = [n for n, good in results.items() if not good]
    log(f"=== Finished: {ok} ok, {len(failed)} failed {failed} ===")


if __name__ == "__main__":
    main()