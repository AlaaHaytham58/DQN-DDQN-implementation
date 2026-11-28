"""Run a list of experiments ONE AFTER ANOTHER (never in parallel).

- If a run crashes, it is logged and the next run still starts.
- Progress is written to tonight_log.txt (open it in the morning).

Usage:
  python run_tonight.py --entity alaa-abdelaziz04-cairo-university
  python run_tonight.py --entity ... --envs MountainCar-v0           # e.g. for your teammate
  python run_tonight.py --entity ... --envs Acrobot-v1 --skip_baselines
  python run_tonight.py --entity ... --dry_run                       # just print the plan
"""
import argparse
import subprocess
import sys
import time
from datetime import datetime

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


def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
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
    a = p.parse_args()

    plan = build_plan(a.envs, a.skip_baselines)
    log(f"=== Starting {len(plan)} runs ===")
    ok, failed = 0, []
    for i, (name, args) in enumerate(plan, 1):
        cmd = [sys.executable, "train.py", *args]
        if a.entity:
            cmd += ["--entity", a.entity]
        log(f"({i}/{len(plan)}) START {name}")
        if a.dry_run:
            continue
        t0 = time.time()
        result = subprocess.run(cmd)
        mins = (time.time() - t0) / 60
        if result.returncode == 0:
            ok += 1
            log(f"({i}/{len(plan)}) DONE  {name}  [{mins:.1f} min]")
        else:
            failed.append(name)
            log(f"({i}/{len(plan)}) FAILED {name} (exit code {result.returncode}) [{mins:.1f} min]")
    log(f"=== Finished: {ok} ok, {len(failed)} failed {failed} ===")


if __name__ == "__main__":
    main()