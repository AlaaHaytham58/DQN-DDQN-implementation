"""Run selected preliminary jobs in separate processes, one CPU thread each."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

JOBS = {
    1: ("ppo", "Acrobot-v1", 300000),
    2: ("a2c", "Acrobot-v1", 300000),
    3: ("ppo", "MountainCar-v0", 500000),
    4: ("a2c", "MountainCar-v0", 500000),
}
ROOT = Path("assignment4/preliminary")


def command(job, member, mode):
    algo, env, steps = JOBS[job]
    return [sys.executable, "-B", "-u", "train.py", "--algo", algo, "--env", env,
            "--total_steps", str(steps), "--episodes", str(steps),
            "--gamma", "0.9", "--lr", "0.001", "--seed", "0", "--device", "cpu",
            "--test_episodes", "100", "--eval_seed", "20000", "--diagnostics",
            "--wandb_mode", mode, "--team_member", member, "--phase", "preliminary",
            "--output_dir", str(ROOT), "--name", f"pre-{member}-{env}-{algo}-g0.9-lr0.001-s0"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("member", help="Your team member label, e.g. Asmahan or Alaa")
    parser.add_argument("jobs", nargs="+", type=int, choices=JOBS,
                        help="1 PPO Acrobot, 2 A2C Acrobot, 3 PPO MountainCar, 4 A2C MountainCar")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(set(args.jobs)) != len(args.jobs):
        parser.error("Choose each job once")
    mode = "offline" if args.offline else "online"
    if args.dry_run:
        for job in args.jobs:
            print(subprocess.list2cmdline(command(job, args.member, mode)))
        return 0

    logs = ROOT / "logs" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
    logs.mkdir(parents=True)
    print(f"Progress logs in {logs}", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", WANDB_SILENT="true",
               WANDB_MODE=mode, WANDB_BASE_URL="https://api.forge.coreweave.com")
    # Each run must get its own W&B ID, including on laptops used for previous runs.
    for key in ("WANDB_RUN_ID", "WANDB_RESUME", "WANDB_SWEEP_ID", "WANDB_DIR"):
        env.pop(key, None)

    def launch(job):
        path = logs / f"job-{job}.log"
        print(f"Starting job {job} {JOBS[job]} ({path})", flush=True)
        with path.open("x", encoding="utf8") as log:
            print(datetime.now(), JOBS[job], mode, file=log, flush=True)
            result = subprocess.run(command(job, args.member, mode), env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            print(datetime.now(), "exit", result.returncode, file=log)
        print(f"Job {job} exited with code {result.returncode}", flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        codes = list(pool.map(launch, args.jobs))
    return int(any(codes))


if __name__ == "__main__":
    sys.exit(main())
