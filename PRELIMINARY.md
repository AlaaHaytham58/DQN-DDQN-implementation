# Assignment 4 preliminary runs

Open PowerShell in DQN-DDQN-implementation. Install dependencies with
`py -m pip install -r requirements.txt` on a new laptop. Both teammates use their own
W&B accounts on the same Forge host and team. On a new laptop run
`py -m wandb login --host https://api.forge.coreweave.com` and authenticate privately.
Keep credentials out of scripts, chat, screenshots and Git.

[Shared workspace](https://forge.coreweave.com/wandb/alaa-abdelaziz04-cairo-university/CMPS458-A4-Actor-Critic)

| Job | Algorithm | Environment | Steps |
| --- | --- | --- | ---: |
| 1 | PPO | Acrobot-v1 | 300000 |
| 2 | A2C | Acrobot-v1 | 300000 |
| 3 | PPO | MountainCar-v0 | 500000 |
| 4 | A2C | MountainCar-v0 | 500000 |

Each execution creates new runs. Check the workspace before launching to avoid
duplicates. Inspect the commands without training with the first example.

```powershell
.\run_preliminary.bat Asmahan 1 2 3 4 --dry-run
```

For a fresh two-laptop batch, run only your own line. Each pair has one job per
environment and algorithm, totalling 800000 steps. Wall time varies by hardware.

```powershell
.\run_preliminary.bat Asmahan 1 4 --workers 2
.\run_preliminary.bat Alaa 2 3 --workers 2
```

For one job use ` .\run_preliminary.bat Alaa 2`. The default is one job at a time.
Keep the terminal open and prevent sleep. Each child uses one CPU thread.
The launcher sets gamma 0.9, learning rate 0.001, training seed 0 and validation
seeds 20000–20099. Each episode cap equals the step budget, so it cannot cut
training short. The other settings follow the algorithm defaults.

## Monitoring

Filter the project workspace by group `preliminary`. Exclude `connectivity` and keep
official experiments in a separate group. Use config columns `team_member`,
`algo`, `env`, `gamma`, `lr` and `seed`. Compare like environments together.
Plot `train/reward`, `train/duration`, `train/actor_loss`, `train/critic_loss`
and `train/total_loss` against `train/total_steps`. Episode statistics arrive at
episode boundaries and optimization metrics arrive after rollouts. Plot
`test/duration` against `test/episode` after training. Compare `train_time_sec`,
`test_mean_reward`, `test_mean_duration`, `test_std_duration` and
`test_success_rate` in the run table. Look for `video` under media.
Create a team report from the selected charts and share it with team members.
Validation uses the existing test metric names. Reserve seeds 10000–10099 for final testing.

The console prints the log directory. Follow a specific job using its printed path,
for example `Get-Content -Wait .\assignment4\preliminary\logs\SESSION\job-1.log`
after replacing SESSION. Estimates cover training only. Check the final exit code.
Each unique run folder holds a final inference checkpoint, results.json,
trajectories.json, videos and W&B data. There is no automatic resume after interruption.

## Offline runs

Add `--offline` to a new batch command if needed. Once connected, list the
preliminary offline directories and sync only the intended completed run.

```powershell
$env:WANDB_BASE_URL = 'https://api.forge.coreweave.com'
Get-ChildItem .\assignment4\preliminary\*\wandb\offline-run-* -Directory | Select-Object -ExpandProperty FullName
py -m wandb sync --entity alaa-abdelaziz04-cairo-university --project CMPS458-A4-Actor-Critic "FULL_OFFLINE_RUN_DIRECTORY"
```

Replace the quoted placeholder with one listed directory. Verify the run, its metrics
and video in the shared workspace. The old sync_wandb.bat targets Assignment 3.
Keep the original offline directory until verification is complete.
