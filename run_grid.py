"""Assignment 4 hyperparameter grid: 3 algorithms x 3 environments x 3 gammas x 3 learning rates = 81 runs.

Each run is a separate process with one CPU thread, logged to W&B group 'grid' and saved under
assignment4/grid/<run_id>/. Cells that already have a results.json there are skipped, so a batch can
be resumed after an interruption. Longest jobs start first.

  py run_grid.py --member Alaa --dry-run                  # list what would run
  py run_grid.py --member Alaa --workers 6                # everything not yet finished
  py run_grid.py --member Alaa --algos sac --envs CartPole-v1 --owner Alaa
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

GAMMAS = (0.5, 0.7, 0.9)
LRS = (1e-3, 1e-4, 1e-5)
CELLS = {i + 1: (g, lr) for i, (g, lr) in enumerate((g, lr) for g in GAMMAS for lr in LRS)}
BUDGET = {"CartPole-v1": 200_000, "Acrobot-v1": 300_000, "MountainCar-v0": 500_000}
ALGOS = ("ppo", "sac", "a2c")
COST = {"sac": 3.0, "ppo": 1.3, "a2c": 1.0}  # rough relative cost per environment step
# Original split of the 81 cells (A4 plan files): Asmahan takes cells from the top, Alaa from the bottom.
ASMAHAN_FIVE = {("CartPole-v1", "ppo"), ("CartPole-v1", "a2c"), ("Acrobot-v1", "sac"),
                ("MountainCar-v0", "ppo"), ("MountainCar-v0", "a2c")}
ROOT = Path("assignment4/grid")


def owner(env, algo, cell):
    top = 5 if (env, algo) in ASMAHAN_FIVE else 4
    return "Asmahan" if cell <= top else "Alaa"


def finished():
    done = set()
    for path in ROOT.glob("*/results.json"):
        c = json.loads(path.read_text(encoding="utf-8"))["config"]
        done.add((c["env"], c["algo"], c["gamma"], c["lr"], c["seed"]))
    return done


def command(env, algo, gamma, lr, member, mode, seed):
    steps = str(BUDGET[env])
    return [sys.executable, "-B", "-u", "train.py", "--algo", algo, "--env", env,
            "--gamma", str(gamma), "--lr", str(lr), "--total_steps", steps, "--episodes", steps,
            "--seed", str(seed), "--device", "cpu", "--wandb_mode", mode, "--team_member", member,
            "--phase", "grid", "--output_dir", str(ROOT),
            "--name", f"grid-{member}-{env}-{algo}-g{gamma}-lr{lr}-s{seed}"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--member", required=True, help="Label of the person whose laptop runs the jobs")
    p.add_argument("--owner", choices=("Asmahan", "Alaa"), help="Only the cells originally assigned to this person")
    p.add_argument("--algos", nargs="+", choices=ALGOS, default=list(ALGOS))
    p.add_argument("--envs", nargs="+", choices=list(BUDGET), default=list(BUDGET))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    done = finished()
    jobs = [(env, algo, cell) for env in a.envs for algo in a.algos for cell in CELLS
            if (a.owner is None or owner(env, algo, cell) == a.owner)
            and (env, algo, *CELLS[cell], a.seed) not in done]
    jobs.sort(key=lambda j: -BUDGET[j[0]] * COST[j[1]])
    mode = "offline" if a.offline else "online"
    print(f"{len(jobs)} runs to do ({len(done)} already finished)", flush=True)
    if a.dry_run:
        for env, algo, cell in jobs:
            print(f"cell {cell} ({owner(env, algo, cell)}):",
                  subprocess.list2cmdline(command(env, algo, *CELLS[cell], a.member, mode, a.seed)))
        return 0

    logs = ROOT / "logs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    logs.mkdir(parents=True)
    env_vars = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_SILENT="true",
                    WANDB_MODE=mode, WANDB_BASE_URL="https://api.forge.coreweave.com")
    for key in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_SWEEP_ID", "WANDB_DIR"):
        env_vars.pop(key, None)
    print(f"Logs in {logs}", flush=True)

    def launch(job):
        env, algo, cell = job
        gamma, lr = CELLS[cell]
        tag = f"{env}-{algo}-g{gamma}-lr{lr}"
        start = datetime.now()
        print(f"[{start:%H:%M:%S}] START {tag}", flush=True)
        with (logs / f"{tag}.log").open("x", encoding="utf8") as log:
            r = subprocess.run(command(env, algo, gamma, lr, a.member, mode, a.seed), env=env_vars,
                               stdout=log, stderr=subprocess.STDOUT)
        print(f"[{datetime.now():%H:%M:%S}] {'DONE' if r.returncode == 0 else 'FAIL'} {tag} "
              f"[{(datetime.now() - start).total_seconds() / 60:.1f} min]", flush=True)
        return r.returncode

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        codes = list(pool.map(launch, jobs))
    print(f"Finished: {codes.count(0)} ok, {len(codes) - codes.count(0)} failed", flush=True)
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
