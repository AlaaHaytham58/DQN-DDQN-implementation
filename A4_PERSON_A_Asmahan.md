# Assignment 4: Person A (Asmahan), review and plan

Reviewed on 16 Dec 2026 against commit `ac019c8`. Partner file: [A4_PERSON_B_Alaa.md](A4_PERSON_B_Alaa.md).
Sections 1 to 3 are identical in both files. Section 4 is the code review of your commit. Section 5 is your task list.

## 0. Summary

- Your A2C, PPO and shared infrastructure are correct and well tested: **21/21 tests pass** on Alaa's laptop. I found no bug in the learning code.
- The PPO implementation items on your checklist are **already done**: algorithm, hyperparameters, checkpoint, tests and smoke tests.
- **No official grid run exists yet.** Only smoke, sanity and preliminary runs exist.
- Two choices must be agreed before the grid starts: **D1** (A2C entropy bonus) and **D8** (which checkpoint to keep). Both come from late-training collapses that we reproduced during this review.
- **Your next job is the grid launcher `run_grid.py`.** Both of us need it before we can train.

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

## 4. Code review of `ac019c8`

**Verdict:** correct and carefully built. No bug in the learning code. The findings below are about experiment protocol (what the launcher must handle), one hyperparameter effect (A2C entropy) and documentation.

**Verified correct:**
- **GAE** (`buffers.py`): it bootstraps V(final observation) on a time-limit truncation but not on termination. It never carries advantages across a reset. A rollout cut bootstraps from `next_value`. Covered by `test_gae_boundaries` and `test_timeout_before_reset`.
- **PPO** (`ppo_agent.py`): clipping applies the minimum after multiplying by the advantage, so it is correct for negative advantages. Old log-probabilities, advantages and returns stay frozen across epochs. Metrics are weighted by minibatch size. Covered by `test_signed_clipping` and `test_epochs_and_frozen_targets`.
- **A2C:** advantages are detached, there is one update per rollout, and gradients are clipped. It fails loudly on non-finite gradients.
- **Evaluation:** deterministic argmax. Final seeds start at 10000, validation seeds at 20000. Success means at least 500 steps on CartPole and `terminated` on Acrobot and MountainCar.
- **Run isolation:** each run gets a uuid folder and files are written in `"x"` mode. `results.json` is written before the video. W&B uses step metrics, and the environment and W&B are cleaned up on exceptions.
- **Assignment 3 code path is unchanged:** only `DEFAULTS` moved to `config.py`, and `get_args` now takes `argv`.
- **Checkpoints round-trip:** `load_a2c` and `load_ppo` give the same actions as the trained model.

**Findings, most important first:**

| # | Severity | Where | Finding | Action |
|---|---|---|---|---|
| 1 | Decide before grid | A2C defaults | **A2C collapses to a uniform policy on Acrobot.** Entropy rises from 0.39 to 1.098 = ln 3, the actor and critic losses go to about 0, and the grad norm falls to 0.003. Training reward goes from −95 around episode 100 to −490 by episode 900. The 96% test success comes from argmax over almost-equal action scores; the rerun on Alaa's laptop got 0%. Likely mechanism, consistent with the logs: with γ = 0.9 and −1 per step, unnormalized advantages are small, so the 0.01 entropy bonus wins. Once the policy is uniform it stops reaching the goal and gets no learning signal. | D1 |
| 2 | Launcher must handle | `config.py`, `--episodes` | The default episode cap is still the A3 value (CartPole 500, Acrobot 300, MountainCar 700), and it stops a run before `--total_steps`. Acrobot would stop at 150k steps or fewer. | Pass `--episodes` equal to the step budget, as `run_preliminary.py` does |
| 3 | Launcher must handle | `train.py` | There is no `--threads` option for A2C, PPO or SAC runs, so runs started by hand in parallel overload the CPU. | Set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` in the launcher, as `run_preliminary.py` does, and note it for manual runs |
| 4 | Should fix | `experiment.py`, `Training.step` | Progress only prints when the phase is `preliminary`. Grid runs, and the review probes, print nothing for 10–20 minutes. | Print whenever `total_steps` is set |
| 5 | Should handle | Report | Only the final checkpoint is saved, and A2C on Acrobot and PPO on CartPole both end worse than their peak. | D8. Show training curves next to test numbers, and don't call the 96% "learned". |
| 6 | Should handle | Q1 timing | `train_time_sec` depends on the laptop and the W&B mode: 2.2 vs 9.5 min for the same job. | D6 |
| 7 | Note | Budget | PPO on CartPole at 3e-4 for 50k steps scores 213.8, against 182.6 for the untrained net. At 1e-3 it reaches 500 inside 200k. | D2 |
| 8 | Minor | `experiment.py`, `Training.reset` | Training episode i uses seed `seed + i`. A run with over 10,000 episodes reuses the final test seeds 10000–10099. That can happen on CartPole if a policy becomes worse than random (about 10 steps per episode, so 20k episodes in 200k steps). The effect is tiny because only the initial state is shared. | Optional: offset the training seeds, for example `seed + 1_000_000 + i` |
| 9 | Minor | `config.py` | `--phase` defaults to `preliminary`, so a run without `--phase` lands in that group. `--optimizer` is unused. `value_coef` has little effect with separate networks and Adam, except through the joint 0.5 grad-norm clip, where the critic's gradient can shrink the actor's step. | Make the launcher always pass `--phase grid`. No code change needed. |
| 10 | Housekeeping | Checklist and tests | The checklist says PPO is pending and that there are 15 tests; PPO is done and there are 21. `test_shared.test_pending` asserts SAC is not implemented, so Alaa updates it together with SAC. The `config.py` description and the `train.py` epilog still say "SAC pending" and `{a2c,ppo}`. | Alaa updates these with SAC |

## 5. Your tasks (Person A)

### 1. Implementation

- [x] Implement PPO algorithm: `ppo_agent.py`
- [x] Implement PPO-specific hyperparameters: rollout 1024, 10 epochs, minibatch 64, clip 0.2, normalized advantages
- [x] Implement PPO checkpoint saving and loading: `load_ppo`
- [x] Implement PPO automated tests: 6 tests in `tests/test_ppo.py`
- [x] Perform PPO smoke tests on all three environments: `assignment4/ppo_smoke`
- [~] Verify PPO learning performance: it learns on Acrobot (85% success) and reaches 500 on CartPole inside 200k steps, then degrades (D8)
- [ ] **Implement the grid launcher `run_grid.py`. Do this first; it blocks both of us.**
  - Reuse the structure of `run_preliminary.py`: one subprocess per run, `OMP_NUM_THREADS`/`MKL_NUM_THREADS=1`, `WANDB_BASE_URL`, remove `WANDB_RUN_ID`/`WANDB_RESUME`/`WANDB_SWEEP_ID`/`WANDB_DIR`, one log file per job, and `--workers`.
  - Build the job list from (algo, env, γ, lr) and the ownership table in section 3. Select jobs by member (`Asmahan` or `Alaa`), with optional `--algos` and `--envs` filters so SAC can be launched later.
  - Pass the D2 budgets as both `--total_steps` and `--episodes`, plus `--phase grid`, `--output_dir assignment4/grid` and `--eval_seed 10000`. Don't pass `--diagnostics`. Use the run name pattern from section 3.
  - Skip a cell when `assignment4/grid/*/results.json` already has the same env, algo, γ, lr and seed, so a batch can resume after a crash or sleep.
  - Support `--dry-run` and `--offline`.
  - Optional: make progress printing unconditional (finding 4).
- [ ] Implement the A3 vs A4 comparison script.
  - Inputs: A3 `results_summary.csv` (CartPole and Acrobot), A3 `results/*.json` (MountainCar), and `results/a4_runs.csv` from Alaa's export script (columns are in Alaa's file).
  - Output: one table per env comparing the best DDQN with the best PPO, SAC and A2C: test mean ± std, success, training time and best γ/lr. Plus one figure.

### 2. Training: 41 runs (cells from section 3)

- [ ] CartPole-v1: PPO cells 1–5, A2C cells 1–5, SAC cells 1–4
- [ ] Acrobot-v1: PPO cells 1–4, A2C cells 1–4, SAC cells 1–5
- [ ] MountainCar-v0: PPO cells 1–5, A2C cells 1–5, SAC cells 1–4

Run the 28 PPO and A2C cells first; they are ready now. Run the 13 SAC cells once Alaa pushes SAC. A rough estimate from your preliminary timings: the 28 PPO and A2C runs take about 5.5 h one at a time, or about 1.5–2 h with 4 workers.

### 3. Training results

Each run folder already contains the checkpoint, training rewards and durations, `train_time_sec` and the config, and W&B upload is automatic in online mode.

- [ ] Check that each assigned cell has a `results.json` with 100 test episodes and `total_env_steps` equal to its budget.
- [ ] Push the run folders (D7).

### 4. Final evaluation and videos, after both laptops have pushed

- [ ] Run `evaluate_best.py` for CartPole PPO, CartPole A2C, Acrobot SAC and MountainCar PPO: 100 episodes on seeds 10000–10099, mean ± std, and the best-model video.
- [ ] Watch the videos and inspect the behaviour. For CartPole, check the diagnostics too.

### 5. Charts and analysis

- [ ] Training reward per env: W&B panel of `train/reward` against `train/total_steps`, for the best run per algorithm and for all 9 cells.
- [ ] Training duration per env: `train/duration`.
- [ ] Training time: bar chart of `train_time_sec`, using runs from the same laptop (D6).
- [ ] Hyperparameter comparison: a γ × lr heatmap of `test_mean_reward` for each (env, algo), plus W&B parallel coordinates.
- [ ] Agree the best hyperparameters with Alaa (D5).
- [ ] Compare with Assignment 3 DDQN.

### 6. Report

- [ ] Algorithm implementation and architecture
- [ ] Q1: training time and performance
- [ ] Q4: comparison with Assignment 3 DDQN
- [ ] Q5: best hyperparameters compared with Assignment 3
- [ ] Limitations
- [ ] README with installation and run commands for a single run, the grid and the evaluation, including W&B login on the Forge host
- [ ] Organize the code on GitHub

**Facts from Assignment 3 for Q4 and Q5:**
- γ = 0.99 was best on every environment. The A4 grid stops at 0.9, so the A4 best γ cannot match A3 by construction. Compare learning rates directly and discuss γ.
- CartPole: DQN and DDQN at γ 0.99, lr 3e-4 reached 500 ± 0, as did several variants. DDQN at γ 0.9 got 191.4. A2C at γ 0.9 got 496–500 in 50k steps.
- Acrobot: DDQN baseline −81.0, best −80.2 (`eps_decay=20000`). γ 0.9 and 0.95 failed (−500).
- MountainCar: only `ddqn-batch_size=64` reached the goal (−117.0 ± 22.8). All others stayed at about −200.

**Limitations to document:**
- One seed per cell.
- The checkpoint choice (D8).
- With γ ≤ 0.9 the effective horizon 1/(1 − γ) is 10 steps or fewer, while reaching the MountainCar goal takes 100+ steps.
- Timing varies across laptops.
- Fixed step budgets.
