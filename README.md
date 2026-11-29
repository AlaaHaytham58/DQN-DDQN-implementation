# CMPS458 Assignment 3: DQN / DDQN with Weights & Biases

## Files
| File | What it does |
|---|---|
| `dqn_agent.py` | Q-network, replay memory, DQN **and** DDQN update (`--algo dqn` / `ddqn`) |
| `train.py` | Trains, logs to W&B, saves the model, runs 100 test episodes, records a video |
| `sweep.yaml` | W&B sweep over gamma, epsilon decay, learning rate, memory size, batch size |
| `run_hparams.py` | One-at-a-time hyperparameter study (2 extra values per parameter, DDQN) |
| `run_tonight.py` | Runs the whole plan (baselines + hyperparameter runs); `--workers N` trains N runs in parallel |
| `run_mountaincar.bat` | Windows one-click: trains the 12 MountainCar-v0 runs (W&B offline) |
| `sync_wandb.bat` | Windows one-click: uploads the offline runs in `wandb/` to the team W&B project |
| `export_results.py` | Downloads all W&B runs into `results_*.csv` |
| `results/` | One JSON per run (config, summary, full train/test history), written by `train.py` |

## Step-by-step

### 1. Setup (once)
```bash
pip install -r requirements.txt
wandb login            # paste the API key from https://wandb.ai/authorize
```
Sign up at wandb.ai with your university email to get the academic plan.
The Quickstart (step 3 of the assignment) is just: `wandb login`, then run any script that calls `wandb.init()` and `wandb.log()`.

### 2. Baseline runs (6 runs = 3 envs × 2 algorithms)
```bash
python train.py --env CartPole-v1    --algo dqn
python train.py --env CartPole-v1    --algo ddqn
python train.py --env Acrobot-v1     --algo dqn
python train.py --env Acrobot-v1     --algo ddqn
python train.py --env MountainCar-v0 --algo dqn
python train.py --env MountainCar-v0 --algo ddqn
```
Each run logs:
- `train/reward`, `train/duration`, `train/epsilon`, `train/loss`, `train/elapsed_sec` (training curves)
- `test/duration`, `test/reward` for each of the 100 test episodes (stability, Q2)
- summary: `train_time_sec`, `test_mean_duration`, `test_std_duration` (DQN vs DDQN, Q1)
- a video in `videos/` that is also uploaded to W&B (deliverable 2)

### 3. Hyperparameter study (Q3)
Option A, by hand: change one parameter at a time and keep the rest at the defaults:
```bash
python train.py --env CartPole-v1 --algo ddqn --gamma 0.9  --no_video
python train.py --env CartPole-v1 --algo ddqn --gamma 0.95 --no_video
python train.py --env CartPole-v1 --algo ddqn --lr 1e-4    --no_video
...
```
Option B, a W&B sweep (gives you the parallel-coordinates and parameter-importance charts):
```bash
wandb sweep sweep.yaml
wandb agent <entity>/CMPS458-A3-DQN/<sweep_id> --count 20
```
Repeat with `env` in `sweep.yaml` set to each environment. Split the runs between the two team members.

### 4. Charts for the report
In the W&B project, group runs by `env` and `algo`, then export these charts as PNG:
1. Training reward vs episode, DQN vs DDQN (one chart per env)
2. Test duration over the 100 test episodes (stability)
3. `train_time_sec` bar chart, DQN vs DDQN
4. Sweep parallel-coordinates and parameter-importance charts

Put the PNGs in `charts/`, or create a W&B Report and put its link in the README.

## Notes per environment
- **CartPole-v1**: easy, solved at 500 steps. Shows DQN's instability well: reward sometimes collapses after it has been solved.
- **Acrobot-v1**: reward is -1 per step, so a shorter test duration is better (about 60 to 100 steps is good).
- **MountainCar-v0**: the hardest one because the reward is sparse (-1 every step, the goal is rarely reached by random actions). It needs slow epsilon decay (`--eps_decay 20000` or more), a big memory and many episodes. Not reaching the goal at all is a normal DQN result, and it makes a good discussion point for Q4.
- Episode duration means different things: higher is better in CartPole, lower is better in Acrobot and MountainCar.

## Report template (answer for each environment)
1. **DQN vs DDQN**: training time (`train_time_sec`), final test reward, speed of convergence. DDQN reduces Q-value over-estimation, so it is usually more stable, at almost the same compute cost.
2. **Stability**: test-duration plot plus mean ± std over the 100 test episodes.
3. **Hyperparameters**: one short paragraph and one chart each for gamma, epsilon decay, learning rate, memory size and batch size.
4. **Suitability**: small discrete action spaces fit DQN well. Sparse rewards (MountainCar) are hard for epsilon-greedy exploration.
