# Assignment 4: Person B (Alaa), status and plan

Written on 16 Dec 2026 against commit `ac019c8`. Partner file: [A4_PERSON_A_Asmahan.md](A4_PERSON_A_Asmahan.md).
Sections 1 to 3 are identical in both files. The full code review of the shared code is in section 4 of Asmahan's file; section 4 here keeps only what affects your work. Section 5 is your task list.

## 0. Summary

- Asmahan's A2C, PPO and shared infrastructure are done and reviewed: correct, with 21/21 tests passing on your laptop (see Setup for the pytest workaround).
- **Your critical path is SAC:** implement it, test it, smoke-test it, run the CartPole sanity check, then propose SAC defaults and budgets. Asmahan's 13 SAC runs wait for this.
- Your 26 PPO and A2C grid runs can start as soon as `run_grid.py` is pushed and D1–D8 are agreed.
- You own the final evaluation script that records **the best model's video** (TA requirement), plus the export and plot scripts.

## 1. Where we are

### Code

| Component | File | Status |
|---|---|---|
| Shared CLI: `train.py --algo a2c\|ppo\|sac` | `config.py`, `train.py` | Done |
| Run lifecycle: budget, episode logs, `results.json`, W&B, video | `experiment.py` | Done |
| 100-episode evaluation, diagnostics, RecordVideo | `evaluation.py` | Done |
| Actor-critic networks: separate actor and critic, 2×128 Tanh | `actor_critic.py` | Done |
| Rollout buffer and GAE | `buffers.py` | Done |
| A2C (bonus) and `load_a2c` | `a2c_agent.py` | Done |
| PPO (clipped, 10 epochs, minibatch 64) and `load_ppo` | `ppo_agent.py` | Done |
| Tests | `tests/` | 21 pass: shared 9, A2C 6, PPO 6 |
| SAC | none yet | **Not started.** `--algo sac` parses, then exits with "not implemented". |
| Grid launcher | none yet | **Not started.** `run_preliminary.py` is the template. |
| Final evaluation, best video, export and plot scripts | none yet | Not started |
| A3 vs A4 comparison script | none yet | Not started |
| A4 README | `README.md` | Still describes Assignment 3 only |

### Runs that exist

All of these use γ = 0.9 and seed 0. They were tested on the **validation seeds 20000+**, so none of these numbers are final results.

| Folder | Env | Algo | lr | Steps | Time\* | Test reward | Success | Note |
|---|---|---|---|---|---|---|---|---|
| `sanity` | CartPole | A2C | 1e-3 | 50k | 1.0 min | 495.9 ± 13.7 | 88% | Learns fast |
| `ppo_sanity` | CartPole | PPO | 3e-4 | 50k | 2.0 min | 213.8 ± 59.9 | 3% | The untrained net scores 182.6 (`initial_validation.json`), so it has barely learned |
| `preliminary` | Acrobot | A2C | 1e-3 | 300k | 9.5 min | −207 ± 91 | 96% | Collapsed to a uniform random policy (D1) |
| `preliminary` | Acrobot | PPO | 1e-3 | 300k | 13.9 min | −342 ± 100 | 85% | Dips at 150k–210k steps, then recovers |
| `preliminary` | MountainCar | A2C | 1e-3 | 500k | 14.3 min | −200 | 0% | Never reaches the goal |
| `preliminary` | MountainCar | PPO | 1e-3 | 500k | 20.7 min | −200 | 0% | Never reaches the goal |

\*Asmahan's laptop, W&B online, 2 workers.

- `smoke/`, `ppo_smoke/` and `check/` are crash tests of 537 steps or fewer. Ignore them.
- The W&B workspace has a 128-step run in group `connectivity`. Exclude it from charts or delete it.

### Probes run during this review

These ran on Alaa's laptop with W&B disabled. All use γ = 0.9, lr = 1e-3, seed 0 and validation seeds. They were not committed.

| Probe | Env, steps | Test reward | Success | What it shows |
|---|---|---|---|---|
| A2C, same config as preliminary | Acrobot, 300k | −500 | 0% | The collapse reproduces: final entropy 1.098 = ln 3. Runs are not bit-identical across laptops. |
| A2C `--entropy_coef 0` | Acrobot, 300k | −153.4 ± 40.4 | 100% | No collapse; the policy becomes deterministic (entropy 0.001) |
| A2C `--normalize_advantages` | Acrobot, 300k | −500 | 0% | Collapses the other way, to a single bad action (entropy 0.000) |
| A2C, default entropy 0.01 | CartPole, 50k | 500.0 ± 0 | 100% | |
| A2C `--entropy_coef 0` | CartPole, 50k | 124.9 ± 7.3 | 0% | Entropy 0 **breaks** CartPole |
| PPO | CartPole, 200k | 359.1 ± 50.7 | 4% | Training reward hit 500 by about 30k steps and held it until about 100k, then fell to about 300–400 |

The same Acrobot A2C job took **2.2 min** on Alaa's laptop (W&B off) and **9.5 min** on Asmahan's (W&B online). Wall-clock times are only comparable within one laptop and one W&B mode (D6).

## 2. Decisions to confirm together before the first grid run

| # | Decision | Recommendation |
|---|---|---|
| D1 | A2C `entropy_coef` | **Keep 0.01.** Setting it to 0 fixes Acrobot but breaks CartPole (table above). The assignment tunes only γ and lr, so keep one fixed value. Report the Acrobot collapse in Q2 and Q3, with the entropy-0 probe as a one-seed ablation. PPO also stays at 0.01. |
| D2 | Step budgets, the same for all three algorithms | **CartPole 200k, Acrobot 300k, MountainCar 500k.** Set `--episodes` to the same number. PPO reaches 500 on CartPole well inside 200k. |
| D3 | Which grid cells each person trains | Table in section 3: A takes cells from the top of the list, B from the bottom. |
| D4 | Settings other than γ and lr | The current `config.py` defaults, seed 0, hidden 128. Alaa fixes the SAC defaults before any SAC grid run. |
| D5 | How to pick the best model per (env, algo) | Over all 9 cells from both laptops, take the highest `test_mean_reward` on the 100 final test episodes (seeds 10000–10099). Break ties by lower `test_std_duration`, then by higher mean training reward over the last 10% of episodes. |
| D6 | Timing fairness | Both laptops use `OMP_NUM_THREADS=1`, 4 workers, W&B online, and nothing else heavy running. Q1 time comparisons use runs from one laptop only. Each laptop has all 9 algo × env pairs at one γ: Alaa owns every γ = 0.9 cell, Asmahan every γ = 0.5 cell. |
| D7 | What to commit | Push every finished grid run folder: `results.json`, the `.pt` checkpoint and the video (`wandb/` is already gitignored). Whoever picks the best model then has every checkpoint. Don't use `--diagnostics` in the grid, because `trajectories.json` adds 1–4 MB per run. Regenerate diagnostics for the best models only. |
| D8 | Which checkpoint to keep | A2C on Acrobot and PPO on CartPole both peak mid-training and end worse. **(a) Keep the final checkpoint (recommended, no code change).** It is the same rule for every algorithm, the grid still picks the best cell, and the degradation becomes a stability finding for Q2. (b) Keep the best checkpoint by validation: every 10% of the budget, run 10 validation episodes on seeds 20000+ and keep the best `state_dict`, excluding validation time from `train_time_sec`. This gives better best-model videos but is a shared-code change plus tests, and must land before any grid run. |

## 3. Grid protocol

**Grid cells.** γ is the outer loop, lr the inner loop.

| Cell | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| γ | 0.5 | 0.5 | 0.5 | 0.7 | 0.7 | 0.7 | 0.9 | 0.9 | 0.9 |
| lr | 1e-3 | 1e-4 | 1e-5 | 1e-3 | 1e-4 | 1e-5 | 1e-3 | 1e-4 | 1e-5 |

**Who trains which cells.** 3 algorithms × 3 envs × 9 cells = 81 runs. Asmahan has 41 and Alaa has 40, matching the original task lists.

| Env | Algo | Asmahan (A) | Alaa (B) |
|---|---|---|---|
| CartPole-v1 | PPO | 1–5 | 6–9 |
| CartPole-v1 | SAC | 1–4 | 5–9 |
| CartPole-v1 | A2C | 1–5 | 6–9 |
| Acrobot-v1 | PPO | 1–4 | 5–9 |
| Acrobot-v1 | SAC | 1–5 | 6–9 |
| Acrobot-v1 | A2C | 1–4 | 5–9 |
| MountainCar-v0 | PPO | 1–5 | 6–9 |
| MountainCar-v0 | SAC | 1–4 | 5–9 |
| MountainCar-v0 | A2C | 1–5 | 6–9 |

Asmahan's 41 = 14 PPO + 14 A2C + 13 SAC. Alaa's 40 = 13 PPO + 13 A2C + 14 SAC.

**Fixed for every grid run:**
- Seed 0, `--device cpu`, defaults per D1 and D4, budgets per D2 with `--episodes` equal to `--total_steps`.
- Final test: 100 episodes on seeds 10000–10099 (the default `--eval_seed`), no `--diagnostics`.
- W&B online, `--phase grid`, `--team_member <name>`, `--output_dir assignment4/grid`.
- Run name: `grid-<member>-<env>-<algo>-g<γ>-lr<lr>-s0`.
- Environment variables: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `WANDB_BASE_URL=https://api.forge.coreweave.com`.

Cell 7 of A2C and PPO on Acrobot and MountainCar has the same config as the preliminary runs. Rerun it anyway under `grid`, because the preliminary runs used validation seeds and diagnostics.

**One run by hand**, until `run_grid.py` exists:

```powershell
$env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1
$env:WANDB_BASE_URL='https://api.forge.coreweave.com'
py -B train.py --algo ppo --env Acrobot-v1 --gamma 0.9 --lr 0.0001 `
  --total_steps 300000 --episodes 300000 --seed 0 --device cpu `
  --wandb_mode online --team_member Alaa --phase grid `
  --output_dir assignment4/grid --name grid-Alaa-Acrobot-v1-ppo-g0.9-lr0.0001-s0
```

**Videos must show the best model (TA requirement).** In Assignment 3 we submitted videos of the baseline runs. The TA wants a video of the best trained model.

- Every run already records one episode of its final model (seed 123). Those are for checking, not for submission.
- The deliverable is **9 videos**, one per (env, algo), of the best model under D5. Record them after both laptops have pushed their runs, with Alaa's `evaluate_best.py`. Save them as `videos/assignment4/<env>-<algo>-best.mp4` and upload them to W&B in group `best`.
- Split as in the original lists. Asmahan records CartPole PPO, CartPole A2C, Acrobot SAC and MountainCar PPO. Alaa records CartPole SAC, Acrobot PPO, Acrobot A2C, MountainCar SAC and MountainCar A2C.
- Optional, for Q4: also record Assignment 3's best DDQN instead of its baseline. On MountainCar that is `models/MountainCar-v0-ddqn-batch_size=64.pt`, the only A3 run that reached the goal (−117). The current A3 MountainCar video shows the failed baseline.

**Order of work:**
1. Both: confirm D1–D8.
2. Asmahan writes and pushes `run_grid.py`. Alaa implements SAC.
3. Both: run your PPO and A2C cells.
4. Alaa pushes SAC and its proposed defaults and budgets. Then both run your SAC cells.
5. Both: push all run folders.
6. Alaa: export, `evaluate_best.py`, the 9 best videos. Asmahan: the A3 vs A4 comparison and the training charts.
7. Both: the report.

## 4. What the review means for your work

The full review is in section 4 of Asmahan's file. These points matter for SAC and for your scripts:

- **Use the shared `Training` object.** Step the environment with `training.step(action)`, call `training.reset()` after `terminated or truncated` unless `training.finished`, and log with `training.log_update(**metrics)`. You then get the step budget, episode logging, `results.json`, evaluation and video for free.
- **Store `terminated`, not `truncated`, as the replay done flag**, so time limits still bootstrap. Same rule as your DQN in A3 and as `rollout_masks`.
- **Log SAC every 1000 env steps (averaged), not after every gradient step.** Hundreds of thousands of W&B calls would inflate `train_time_sec`, and Q1 compares training times.
- **Two launcher gotchas apply to manual runs too:** set `--episodes` equal to `--total_steps`, and set `OMP_NUM_THREADS=1` (findings 2 and 3 in the review).
- `tests/test_shared.py::test_pending` asserts SAC is not implemented, so update it in the same commit as SAC. `test_cleanup` passes `--algo sac` with a mock trainer and keeps working as long as the SAC arguments parse.
- Update the "SAC pending" description in `config.py` and the `{a2c,ppo}` epilog in `train.py`.

## 5. Your tasks (Person B)

### 0. Setup (once)

```powershell
py -m pip install -r requirements.txt
py -m wandb login --host https://api.forge.coreweave.com   # your own account; keep the key out of Git
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD=1; py -m pytest -q tests  # expect 21 passed
```

The environment variable works around a broken global `allure` pytest plugin on this laptop. It has nothing to do with our code.

### 1. Implementation

#### SAC (critical path): new file `sac_agent.py`

Use discrete SAC (Christodoulou 2019, "Soft Actor-Critic for Discrete Action Settings"). Spinning Up's SAC page covers the continuous version; the discrete changes are below.

- **Actor** π(a|s): MLP from `n_obs` through 128 and 128 to `n_actions` logits, the same shape as `ActorCritic.actor`. Use softmax for probabilities and `log_softmax` for log-probabilities.
- **Twin critics** Q1 and Q2: MLP from `n_obs` through 128 and 128 to `n_actions`, giving Q for every action at once. Keep target copies updated by Polyak averaging with τ = 0.005, as in A3 DDQN.
- **Replay buffer:** store (s, a, r, s′, terminated). Proposed size 100k, batch 128 (the A3 value). For the first 1000 steps take random actions with `training.env.action_space.sample()`, which is already seeded. After that, do one gradient update per env step.
- **Critic target.** Compute the expectation exactly over actions instead of sampling:
  `y = r + γ(1 − terminated) · Σ_a′ π(a′|s′) · [min_i Q̄_i(s′, a′) − α log π(a′|s′)]`
  Critic loss: `MSE(Q1(s,a), y) + MSE(Q2(s,a), y)`.
- **Actor loss:** `mean_s Σ_a π(a|s) · [α log π(a|s) − min_i Q_i(s,a)]`. Detach Q here; only the actor updates.
- **Temperature α:** learn `log_alpha`. With entropy `H = −Σ_a π log π`, the loss is `log_alpha * (H − H_target).detach()`, averaged over the batch. α falls when entropy is above target and rises when it is below.
  - `H_target = target_entropy_ratio × log(n_actions)`. The paper uses 0.98, which often keeps the policy too random with 2–3 actions.
  - Expose `--target_entropy_ratio`, try 0.98 and about 0.5–0.7 in the sanity run, and fix one value before the grid.
- **Grid hyperparameters:** γ goes into the critic target. Use the grid lr for the actor, the critics and α alike, so "lr" means the same thing for all three algorithms. Say so in the report.
- **Deterministic action:** argmax of the actor logits under `torch.inference_mode()`. Return `act(obs, deterministic=True) -> int`, the same callback contract as A2C and PPO.
- **Logging:** keep running means of `critic_loss`, `actor_loss`, `alpha`, `alpha_loss`, `entropy` and `q_mean`, and call `training.log_update(...)` every 1000 env steps.
- **Checkpoint:** save `sac.pt` with the actor and critic state, `n_obs`, `n_actions`, `hidden`, `env`, `algo="sac"` and `config`. `load_sac(path, device)` returns the actor's `act`, like `load_a2c`.
- **Integration:**
  - In `experiment.py`, `run_experiment` (line 90): add `if trainer is None and cfg["algo"] == "sac": from sac_agent import train_sac`.
  - In `config.py`, `actor_args`: add an `if algo == "sac":` block with `--buffer_size`, `--batch_size`, `--tau`, `--learning_starts`, `--target_entropy_ratio` and validation.

Loop skeleton:

```python
def train_sac(training, device, folder):
    cfg = training.cfg
    obs = training.obs
    while not training.finished:
        if training.steps < cfg["learning_starts"]:
            action = training.env.action_space.sample()
        else:
            action = sample_from_actor(obs)
        next_obs, reward, terminated, truncated, _ = training.step(action)
        replay.add(obs, action, reward, next_obs, terminated)  # terminated only
        if terminated or truncated:
            if not training.finished:
                obs = training.reset()
        else:
            obs = next_obs
        if training.steps >= cfg["learning_starts"]:
            update(replay.sample(cfg["batch_size"]))  # critics, actor, alpha, then Polyak
        if training.steps % 1000 == 0:
            training.log_update(**running_means())
    save_checkpoint(folder / "sac.pt")
    return actor.eval().act
```

**Tests:** new `tests/test_sac.py`, modelled on `tests/test_a2c.py`.
- [ ] Shapes for all 3 envs: actor probabilities sum to 1, critics return (batch, n_actions).
- [ ] Hand-computed target: a terminated transition gives y = r, a truncated one bootstraps.
- [ ] Polyak update: τ = 1 copies the weights, τ = 0 leaves them unchanged.
- [ ] α moves the right way: entropy above target means α falls after one step.
- [ ] One update changes the actor and both critics but not the target networks.
- [ ] Checkpoint round-trip: `load_sac` gives the same actions.
- [ ] Runner: `run_experiment` with `--total_steps` a little above `learning_starts` writes `results.json` and `sac.pt`.
- [ ] Replace `test_shared.test_pending`.

**Smoke and sanity runs:**

```powershell
foreach ($e in 'CartPole-v1','Acrobot-v1','MountainCar-v0') {
  py -B train.py --algo sac --env $e --total_steps 1500 --episodes 1500 --test_episodes 3 --no_video --output_dir assignment4/sac_smoke
}
py -B train.py --algo sac --env CartPole-v1 --gamma 0.9 --lr 0.001 --total_steps 50000 --episodes 50000 `
  --eval_seed 20000 --output_dir assignment4/sac_sanity
```

- [ ] Sanity goal: test mean of 475 or more on CartPole at γ 0.9 and lr 1e-3, within the CartPole budget (200k).
- [ ] Note steps per second, then propose SAC budgets. Default to the same budgets as PPO and A2C (D2) so Q1 is a fair comparison.
- [ ] Push SAC as soon as it passes, so Asmahan can start her 13 SAC cells.

#### Final evaluation and best video: `evaluate_best.py`

This is the TA's best-model video requirement.

- [ ] Scan `assignment4/grid/*/results.json`, group the runs by (env, algo), and pick the best run with rule D5.
- [ ] Load its checkpoint with `load_a2c`, `load_ppo` or `load_sac`. Run `evaluation.evaluate(env, act, 100, diagnostics=True, seed_start=10000)`. Check that the numbers match the run's `results.json`; evaluation is deterministic, so they should.
- [ ] Record the video with `evaluation.record` and copy it to `videos/assignment4/<env>-<algo>-best.mp4`.
- [ ] Write `results/a4_best.csv` with env, algo, run_id, γ, lr, member, test mean ± std of reward and duration, success rate and `train_time_sec`.
- [ ] Optional: with `--wandb`, log one run per best model in group `best`, with the video and the 100-episode `test/duration` curve.
- [ ] CLI: `py evaluate_best.py --all`, or `--env Acrobot-v1 --algo ppo` for one pair.

#### Results export and plots: `export_a4.py`

- [ ] `results/a4_runs.csv`, one row per grid run, with columns: `run_id, member, env, algo, gamma, lr, seed, total_env_steps, episodes, train_time_sec, test_mean_reward, test_std_reward, test_mean_duration, test_std_duration, test_success_rate, last10pct_train_reward`. Asmahan's comparison script reads this file.
- [ ] `results/a4_test_episodes.csv` with `run_id, env, algo, gamma, lr, episode, duration, reward, success`.
- [ ] Figures in `charts/a4/`, per env:
  - the 100-episode test duration of the best PPO, SAC and A2C models, with the A3 best DDQN for reference (A3 test episodes are in `results_test.csv` and `results/*.json`);
  - test reward bars with std;
  - success-rate bars;
  - a stability chart of the std of test duration.

### 2. Training: 40 runs (cells from section 3)

- [ ] CartPole-v1: PPO cells 6–9, A2C cells 6–9, SAC cells 5–9
- [ ] Acrobot-v1: PPO cells 5–9, A2C cells 5–9, SAC cells 6–9
- [ ] MountainCar-v0: PPO cells 6–9, A2C cells 6–9, SAC cells 5–9

Start the 26 PPO and A2C runs once `run_grid.py` is pushed, and run them while you work on SAC. Then run the 14 SAC cells. Your laptop is fast: 2.2 min for a 300k Acrobot A2C run with W&B off, though online W&B adds some time. Measure the first runs before you plan the rest.

### 3. Training results

Each run folder already holds the checkpoint, training rewards and durations, `train_time_sec` and the config, and W&B upload is automatic in online mode.

- [ ] Check that each assigned cell has a `results.json` with 100 test episodes and `total_env_steps` equal to its budget.
- [ ] Push the run folders (D7).

### 4. Final evaluation and videos, after both laptops have pushed

- [ ] Run `evaluate_best.py` for CartPole SAC, Acrobot PPO, Acrobot A2C, MountainCar SAC and MountainCar A2C. The 100-episode mean ± std goes into `results/a4_best.csv`, and each best-model video into `videos/assignment4/`.
- [ ] Watch the videos and describe what each agent does. For example, does the Acrobot agent swing up consistently, and does the MountainCar agent ever build momentum?

### 5. Charts and analysis

- [ ] 100-episode test duration figures (Q2). Higher is better on CartPole; lower is better on Acrobot and MountainCar.
- [ ] Evaluation reward comparison
- [ ] Success-rate comparison
- [ ] Stability: std of test duration across algorithms and across the 9 cells
- [ ] Analyse standard deviations. A std of 0 on MountainCar at −200 means the agent always fails; it does not mean the agent is stable.
- [ ] Analyse the trained agents' behaviour
- [ ] Agree the best hyperparameters with Asmahan (D5)

### 6. Report

- [ ] Experimental setup: hardware for each laptop, step budgets, seeds (final test 10000–10099, validation 20000+), and the best-model rule D5.
- [ ] The three environments:

  | Env | Observations | Actions | Reward | Episode cap | Success |
  |---|---|---|---|---|---|
  | CartPole-v1 | 4 | 2 | +1 per step | 500 | Lasting 500 steps |
  | Acrobot-v1 | 6 | 3 | −1 per step | 500 | Reaching the target height |
  | MountainCar-v0 | 2 | 3 | −1 per step | 200 | Reaching the flag |

- [ ] Hyperparameter search method: a 3 × 3 grid of γ ∈ {0.5, 0.7, 0.9} and lr ∈ {1e-3, 1e-4, 1e-5}, one seed, fixed budgets, all other settings fixed (D1, D4), split between two laptops.
- [ ] Q2: stability, with test-duration figures. Include the late-training degradation seen in A2C on Acrobot and PPO on CartPole, and the entropy ablation.
- [ ] Q3: how well suited policy gradient is to each environment:
  - CartPole: dense reward, so policy gradient works well (A2C 496–500 in 50k steps).
  - Acrobot: it works, but the entropy and advantage scale cause collapses.
  - MountainCar: sparse reward and γ ≤ 0.9, so on-policy policy gradient without an exploration bonus fails. Discuss whether SAC's entropy term helps.
- [ ] Insert the charts and tables.
- [ ] Format the final report.
- [ ] Organize the videos (`videos/assignment4/`) and charts (`charts/a4/`) on GitHub.
- [ ] Submission TXT file with team information and the repository link.
