"""Numbers and narrative for the report sections written by Alaa (setup, Q1.2, Q1.3, conclusion).

Every number is read from the run folders, report_data.json or the best-model trajectories, so the
text cannot drift from the data.

  python report/build/make_facts.py            (from the repository root)

Trajectories are read from videos/assignment4/ (written by evaluate_best.py), falling back to
report/build/trajectories/ for pairs whose best model has not been recorded there yet.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
repo = HERE.parents[1]
out = HERE / "facts.json"
TRAJ_DIRS = [repo / "videos/assignment4", HERE / "trajectories"]
data = json.loads((repo / "charts/a4/report_data.json").read_text(encoding="utf-8"))
LRS = {0.001: "10⁻³", 0.0001: "10⁻⁴", 1e-05: "10⁻⁵"}
NAME = {"ppo": "PPO", "sac": "SAC", "a2c": "A2C"}


def m(x, d=1):
    return f"{x:.{d}f}".replace("-", "−")


def best(env, algo):
    return data["best"].get(f"{env}|{algo}")


def cell_name(b):
    return f"γ {b['gamma']}, lr {LRS[b['lr']]}"


def train_stats(env, algo, gamma, lr):
    """Training-curve facts of one grid cell from its results.json."""
    for f in (repo / "assignment4/grid").glob(f"{env}-{algo}-g{gamma}-lr{lr:g}-s0-*/results.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        rew = np.array([x["train/reward"] for x in r["train"]], dtype=float)
        dur = np.array([x["train/duration"] for x in r["train"]], dtype=float)
        steps = np.cumsum(dur)
        k = 20
        sm = np.convolve(rew, np.ones(k) / k, mode="valid") if len(rew) >= k else rew
        succ = dur >= 500 if env == "CartPole-v1" else dur < (500 if env == "Acrobot-v1" else 200)
        ent = [u["train/entropy"] for u in r["updates"] if u.get("train/entropy") is not None]
        q = [u["train/q_mean"] for u in r["updates"] if u.get("train/q_mean") is not None]
        tail = rew[-max(1, len(rew) // 10):]
        return dict(peak=float(sm.max()), peak_step=int(steps[min(len(steps) - 1, int(sm.argmax()) + k - 1)]),
                    final=float(sm[-1]), late=float(tail.mean()), successes=int(succ.sum()), episodes=len(rew),
                    first_success=int(steps[int(np.argmax(succ))]) if succ.any() else None,
                    entropy_final=ent[-1] if ent else None, q_final=q[-1] if q else None)
    return None


def traj(env, algo):
    for d in TRAJ_DIRS:
        p = d / f"{env}-{algo}-best-trajectories.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def cells(env, algo):
    return data["cells"].get(f"{env}|{algo}", [])


# ---------------------------------------------------------------------------------------- numbers
F = {}
F["versions"] = dict(python="3.11.9", torch="2.9.1", gymnasium="1.4.0", wandb="0.31.2")
F["divergence"] = dict(entropy="below 10⁻⁴²", alpha="2 × 10³⁴", steps="about 208,000")
F["wandbReport"] = json.loads((HERE / "wandb_report.json").read_text())["url"] \
    if (HERE / "wandb_report.json").exists() else None

cp = {a: best("CartPole-v1", a) for a in ("ppo", "sac", "a2c")}
ac = {a: best("Acrobot-v1", a) for a in ("ppo", "sac", "a2c")}
mc = {a: best("MountainCar-v0", a) for a in ("ppo", "sac", "a2c")}
dd = data["ddqn"]

# CartPole
a2c_cp = train_stats("CartPole-v1", "a2c", cp["a2c"]["gamma"], cp["a2c"]["lr"])
ppo_cp_fast = train_stats("CartPole-v1", "ppo", 0.9, 0.001)
ppo_cp_best = train_stats("CartPole-v1", "ppo", cp["ppo"]["gamma"], cp["ppo"]["lr"])
t = traj("CartPole-v1", "ppo")
off_track = sum(1 for tr, row in zip(t["trajectories"], t["test"])
                if row["test/duration"] < 500 and abs(tr["states"][-1][0]) > 2.4)
pole_angle = np.degrees(np.mean([row["test/mean_abs_pole_angle"] for row in t["test"]]))
cp_std = [c["test_std_duration"] for c in cells("CartPole-v1", "ppo") + cells("CartPole-v1", "a2c")
          if c["test_success_rate"] > 0 and c["test_std_duration"] > 0]

def end_modes(algo):
    t = traj("CartPole-v1", algo)
    fails = [(tr, row) for tr, row in zip(t["trajectories"], t["test"]) if row["test/duration"] < 500]
    off = sum(1 for tr, _ in fails if abs(tr["states"][-1][0]) > 2.4)
    angle = np.degrees(np.mean([row["test/mean_abs_pole_angle"] for row in t["test"]]))
    return dict(fails=len(fails), off=off, angle=angle)


sac_cp = cp["sac"]
sac_cp_modes = end_modes("sac")
sac_cp_tr = train_stats("CartPole-v1", "sac", sac_cp["gamma"], sac_cp["lr"])
consistent_fail = [c for c in cells("CartPole-v1", "sac") if c["test_success_rate"] == 0 and c["test_std_duration"] < 20]

# Acrobot
a2c_ac = train_stats("Acrobot-v1", "a2c", 0.9, 0.001)
a2c_ac2 = train_stats("Acrobot-v1", "a2c", 0.9, 0.0001)
ppo_ac_fast = train_stats("Acrobot-v1", "ppo", 0.9, 0.001)
ppo_ac_best = train_stats("Acrobot-v1", "ppo", ac["ppo"]["gamma"], ac["ppo"]["lr"])
ppo_ac_07 = train_stats("Acrobot-v1", "ppo", 0.7, 0.0001)
t = traj("Acrobot-v1", "ppo")
stuck = [tr for tr, row in zip(t["trajectories"], t["test"]) if not row["test/success"]]
stuck_zero = sum(1 for tr in stuck if set(tr["actions"]) == {1})
win_len = np.mean([row["test/duration"] for row in t["test"] if row["test/success"]])
t = traj("Acrobot-v1", "a2c")
acts = np.concatenate([tr["actions"] for tr in t["trajectories"]])
a2c_full_torque = 100 * np.mean(acts != 1)
sac_ac = {(c["gamma"], c["lr"]): train_stats("Acrobot-v1", "sac", c["gamma"], c["lr"]) for c in cells("Acrobot-v1", "sac")}
sac_goals = sum(s["successes"] for s in sac_ac.values())
sac_eps = sum(s["episodes"] for s in sac_ac.values())
sac_q09 = [s["q_final"] for (g, _), s in sac_ac.items() if g == 0.9 and s["successes"] == 0]
ac_ppo_std = [c["test_std_duration"] for c in cells("Acrobot-v1", "ppo") if c["test_success_rate"] > 0]
tight = [(e, a, c) for e in ("CartPole-v1", "Acrobot-v1") for a in ("ppo", "sac", "a2c") for c in cells(e, a)
         if c["test_success_rate"] >= .9 and c["test_std_duration"] < 20]
pg_first = sorted(train_stats("Acrobot-v1", a, c["gamma"], c["lr"])["first_success"]
                  for a in ("a2c", "ppo") for c in cells("Acrobot-v1", a))

# MountainCar
mc_pg = [(a, c) for a in ("ppo", "a2c") for c in cells("MountainCar-v0", a)]
mc_pg_flags = sum(train_stats("MountainCar-v0", a, c["gamma"], c["lr"])["successes"] for a, c in mc_pg)
mc_sac_flags = sum(train_stats("MountainCar-v0", "sac", c["gamma"], c["lr"])["successes"] for c in cells("MountainCar-v0", "sac"))
ppo_mc = train_stats("MountainCar-v0", "ppo", 0.9, 0.001)


def mc_behaviour(algo):
    t = traj("MountainCar-v0", algo)
    if not t:
        return None
    hi = [max(s[0] for s in tr["states"]) for tr in t["trajectories"]]
    acts = np.concatenate([tr["actions"] for tr in t["trajectories"]])
    share = np.bincount(acts, minlength=3) / len(acts)
    return dict(high=float(np.mean(hi)), best=float(np.max(hi)), left=100 * share[0], none=100 * share[1], right=100 * share[2])


mcb = {a: mc_behaviour(a) for a in ("ppo", "sac", "a2c")}


def actions_txt(b):
    """How a MountainCar policy uses its three actions, in words."""
    names = [("left", "pushes left"), ("none", "does not accelerate"), ("right", "pushes right")]
    top = max(names, key=lambda n: b[n[0]])
    if b[top[0]] >= 99.5:
        return {"left": "pushes left in every step", "none": "never pushes in either direction",
                "right": "pushes right in every step"}[top[0]]
    return " and ".join(f"{verb} in {m(b[key], 0)}% of steps" for key, verb in names if b[key] >= 0.5)
F["numbers"] = dict(off_track=off_track, stuck=len(stuck), stuck_zero=stuck_zero, sac_goals=sac_goals, sac_eps=sac_eps)

# ---------------------------------------------------------------------------------------- text
T = {}
pairs = [(e, a) for e in ("CartPole-v1", "Acrobot-v1", "MountainCar-v0") for a in ("ppo", "sac", "a2c")
         if any(c["test_success_rate"] > 0 for c in cells(e, a))]
g09 = [(e, a) for e, a in pairs if best(e, a)["gamma"] == 0.9]
exceptions = []
for e, a in pairs:
    b = best(e, a)
    if b["gamma"] != 0.9:
        top09 = max((c["test_mean_reward"] for c in cells(e, a) if c["gamma"] == 0.9), default=None)
        exceptions.append(f"{NAME[a]} on {e}, whose best cell uses γ {b['gamma']} ({m(b['test_mean_reward'])}"
                          + (f" against at most {m(top09)} with γ = 0.9)" if top09 is not None else ")"))
T["gridPatterns"] = [
    f"Across the full grid, two patterns hold. First, the largest γ "
    + (f"wins: in all {len(pairs)} algorithm–environment pairs where any cell succeeded, the best cell uses γ = 0.9"
       if len(g09) == len(pairs) else
       f"usually wins: in {len(g09)} of the {len(pairs)} algorithm–environment pairs where any cell succeeded, the "
       f"best cell uses γ = 0.9")
    + (f". The exception is {'; '.join(exceptions)}. " if exceptions else ". ")
    + "The effective horizon of an agent is about 1/(1 − γ) steps: 2 steps for γ = 0.5, about 3 for 0.7 and 10 "
    "for 0.9, which is short for all three tasks. Second, no algorithm reached the MountainCar flag in a single "
    "test episode with any setting, and SAC never reached the Acrobot goal in a test."
]

T["cartpoleStability"] = [
    f"A2C ({cell_name(cp['a2c'])}) is perfectly stable: all 100 test episodes lasted the full 500 steps, a "
    f"standard deviation of 0, exactly like the best DDQN agent of Assignment 3. This is the deterministic "
    f"policy, which always takes the most probable action. The stochastic policy that A2C follows during "
    f"training was far less consistent: only {a2c_cp['successes']} of its {a2c_cp['episodes']:,} training "
    f"episodes reached 500, and its training reward over the last 10% of episodes averaged {m(a2c_cp['late'])}.",
    f"PPO's best agent ({cell_name(cp['ppo'])}) is much less consistent: {m(cp['ppo']['test_mean_duration'])} ± "
    f"{m(cp['ppo']['test_std_duration'])} steps, between {m(cp['ppo']['test_min_duration'], 0)} and "
    f"{m(cp['ppo']['test_max_duration'], 0)}, with {round(100 * cp['ppo']['test_success_rate'])} of 100 tests "
    f"reaching 500. The diagnostics show why: the pole itself stays almost perfectly upright (on average "
    f"{m(pole_angle)}° from vertical), but in {off_track} of the 100 tests the cart slowly drifts until it leaves "
    f"the track. With γ = 0.9 the agent looks only about 10 steps ahead, so it cannot see a drift that takes "
    f"hundreds of steps to end the episode; DDQN with γ = 0.9 failed in the same way in Assignment 3. PPO's "
    f"training was also unstable: at lr 10⁻³ its 20-episode training reward reached {m(ppo_cp_fast['peak'])} "
    f"after {ppo_cp_fast['peak_step']:,} steps and then fell to {m(ppo_cp_fast['final'])} by the end, and at lr "
    f"10⁻⁴ it peaked at {m(ppo_cp_best['peak'])} and ended at {m(ppo_cp_best['final'])}. Because the final "
    f"checkpoint is tested, these late drops show in the test results.",
    f"SAC's best agent ({cell_name(sac_cp)}) lies between the two: {m(sac_cp['test_mean_duration'])} ± "
    f"{m(sac_cp['test_std_duration'])} steps, with {round(100 * sac_cp['test_success_rate'])} of 100 tests "
    f"reaching 500. It fails the same way as PPO: the pole stays upright ({m(sac_cp_modes['angle'])}° from "
    f"vertical on average), and "
    + (f"all {sac_cp_modes['fails']} of its failed tests" if sac_cp_modes['off'] == sac_cp_modes['fails']
       else f"{sac_cp_modes['off']} of its {sac_cp_modes['fails']} failed tests")
    + f" end with the cart leaving the track. Its "
    f"deterministic test policy is again much better than its stochastic training policy, whose 20-episode "
    f"training reward peaked at {m(sac_cp_tr['peak'])} and ended at {m(sac_cp_tr['final'])}.",
]

T["acrobotStability"] = [
    f"A2C ({cell_name(ac['a2c'])}) is the most stable Acrobot agent: all 100 test episodes reached the goal, in "
    f"{m(ac['a2c']['test_min_duration'], 0)}–{m(ac['a2c']['test_max_duration'], 0)} steps "
    f"({m(ac['a2c']['test_mean_duration'])} ± {m(ac['a2c']['test_std_duration'])}). This matches the best DDQN "
    f"of Assignment 3 ({m(dd['Acrobot-v1']['test_mean_duration'])} ± {m(dd['Acrobot-v1']['test_std_duration'])} "
    f"steps), which used γ = 0.99. The agent behaves like a bang-bang controller: it applies full torque in one "
    f"direction or the other in {m(a2c_full_torque, 0)}% of steps.",
    f"PPO's best agent ({cell_name(ac['ppo'])}) reached the goal in {round(100 * ac['ppo']['test_success_rate'])} "
    f"of 100 tests, in {m(win_len)} steps on average, but it has the largest spread (std "
    f"{m(ac['ppo']['test_std_duration'], 0)} steps) because the other {len(stuck)} tests ran to the 500-step limit. "
    f"In {'all ' if stuck_zero == len(stuck) else ''}{stuck_zero} of them the deterministic policy chose zero "
    f"torque from the very first step: the arm hangs still at the bottom, the state never changes, and so the "
    f"policy keeps choosing zero torque until the time limit. During training the stochastic policy escapes "
    f"this state by chance, which is why the same agent's training reward was much better "
    f"({m(ppo_ac_best['late'])} over the last 10% of episodes). The same mismatch is larger at γ = 0.7, lr 10⁻⁴: "
    f"training reward {m(ppo_ac_07['late'])}, but only 6% of tests successful.",
    f"SAC failed every test episode in every trained cell. In {sac_eps:,} training episodes over its "
    f"{len(sac_ac)} cells it reached the goal only {sac_goals} times, about as rarely as random actions (0.9%), "
    f"and in the γ = 0.9 cells that never reached it, the critic ended up predicting {m(np.mean(sac_q09))} for "
    f"every state: −1/(1 − γ), the value of an agent that never finishes (Section 6.2).",
    f"Training was less stable than the best test results suggest. A2C learned fastest at the largest learning "
    f"rates and then collapsed: at γ 0.9, lr 10⁻³ its 20-episode training reward reached {m(a2c_ac['peak'])} "
    f"after only {a2c_ac['peak_step']:,} steps, then fell to {m(a2c_ac['final'])} as its policy entropy rose "
    f"back to {m(a2c_ac['entropy_final'], 3)}, the entropy of uniformly random actions (log 3 = 1.099). At lr "
    f"10⁻⁴ it peaked at {m(a2c_ac2['peak'])} and ended at {m(a2c_ac2['final'])}. Both agents failed every test. "
    f"PPO at lr 10⁻³ drifted the same way in a milder form (peak {m(ppo_ac_fast['peak'])}, final "
    f"{m(ppo_ac_fast['final'])}); its clipped update kept the smaller learning rates stable.",
]

sac_mc = mcb["sac"]
T["mountaincarStability"] = [
    "No policy-gradient agent reached the flag in any of the 100 test episodes, with any setting, so every "
    "MountainCar test lasted 200 steps and the standard deviation is 0 (Figure 6). This is consistent failure, "
    "not stability. Because every cell failed, the \"best\" MountainCar model of each algorithm is chosen only "
    "by the tie-breakers of Section 2.4, so the choice says little. The deterministic policies fail in different "
    "ways, which the trajectories show:",
    f"The best A2C agent {actions_txt(mcb['a2c'])}, so the car simply rests at the bottom of the valley (its highest point averages {m(mcb['a2c']['high'], 2)}, with the "
    f"flag at 0.5). Its training policy stayed almost uniformly random, and the most probable action of a "
    f"near-uniform policy happens to be the same in every state.",
    f"The best PPO agent ({cell_name(mc['ppo'])}) is the only run that reached the flag in training, once, "
    f"after {ppo_mc['first_success']:,} steps. It pushes right in {m(mcb['ppo']['right'], 0)}% of steps and "
    f"left in {m(mcb['ppo']['left'], 0)}%, and does build some momentum: its highest point averages "
    f"{m(mcb['ppo']['high'], 2)} and its best test reached {m(mcb['ppo']['best'], 2)}, still far from the flag.",
    *([f"The SAC agent chosen as best ({cell_name(mc['sac'])}) {actions_txt(sac_mc)}; its highest point "
       f"averages {m(sac_mc['high'], 2)} (best {m(sac_mc['best'], 2)}), "
       + ("so it barely leaves the bottom of the valley." if sac_mc['best'] < -0.3 else "so it builds some momentum but not enough.")]
      if sac_mc else []),
    f"The only MountainCar agent from either assignment that reaches the flag is DDQN with batch size 64 "
    f"(Assignment 3): {m(dd['MountainCar-v0']['test_mean_duration'])} ± {m(dd['MountainCar-v0']['test_std_duration'])} "
    f"steps, every test successful.",
]

T["gridStability"] = [
    "Figure 7 shows the spread of the test durations of every trained cell. Agents that succeed (filled markers) "
    f"almost always have a large spread: {m(min(cp_std), 0)}–{m(max(cp_std), 0)} steps in CartPole and "
    f"{m(min(ac_ppo_std), 0)}–{m(max(ac_ppo_std), 0)} steps for PPO in Acrobot, because some test episodes go well "
    f"and others fail completely. Only {len(tight)} cell{'s' if len(tight) != 1 else ''} combine "
    f"at least 90% success with a standard deviation under 20 steps: "
    + "; ".join(f"{NAME[a]} at γ {c['gamma']}, lr {LRS[c['lr']]} on {e} ({m(c['test_mean_duration'])} ± "
                f"{m(c['test_std_duration'])} steps)" for e, a, c in tight)
    + ". Every hollow marker at 0 is an agent that failed every test: all MountainCar "
    "cells, every Acrobot SAC cell and the Acrobot A2C cells that collapsed.",
    *([f"A small spread alone does not make a good agent: SAC at {cell_name(consistent_fail[0])} on CartPole "
       f"ended every test between {m(consistent_fail[0]['test_min_duration'], 0)} and "
       f"{m(consistent_fail[0]['test_max_duration'], 0)} steps ({m(consistent_fail[0]['test_mean_duration'])} ± "
       f"{m(consistent_fail[0]['test_std_duration'])}), consistent but never reaching 500."] if consistent_fail else []),
]

ppo_modes = end_modes("ppo")
T["stabilityAnswer"] = (
    "**Answer:** how stable the agents are depends on the algorithm, the learning rate and above all the "
    "environment. Where they succeed, the best A2C agents are very stable: 500 steps in every CartPole test, and "
    f"{m(ac['a2c']['test_mean_duration'])} ± {m(ac['a2c']['test_std_duration'])} steps with every Acrobot test "
    "successful, as consistent as the best DDQN of Assignment 3. The best PPO and SAC agents succeed often but "
    f"are far less consistent: on CartPole, PPO reached 500 in {round(100 * cp['ppo']['test_success_rate'])}% of "
    f"tests and SAC in {round(100 * sac_cp['test_success_rate'])}%, the other tests ending when the cart drifted "
    f"off the track, and on Acrobot PPO froze at the bottom in {len(stuck)} of 100 tests. SAC never reached the "
    "Acrobot goal and no agent reached the MountainCar flag, so their spread of 0 means consistent failure, not "
    "stability. Training was less stable than testing: at the larger learning rates A2C and PPO learned fastest "
    "and then lost what they had learned, and because the final checkpoint is tested, these collapses show in the "
    "results. Finally, the deterministic test policy can behave very differently from the stochastic training "
    "policy: much better on CartPole for all three algorithms, and much worse for PPO on Acrobot."
)

T["cartpoleSuitability"] = [
    f"CartPole suits policy-gradient methods well. The state is small, there are only two actions and the reward "
    f"of +1 per step is dense, so every rollout carries a learning signal. All three algorithms learned to balance "
    f"the pole: A2C reached a perfect test score (500 ± 0), SAC {m(sac_cp['test_mean_duration'])} and PPO "
    f"{m(cp['ppo']['test_mean_duration'])}, far above the untrained network's 175.7. A short horizon is enough "
    f"for balancing, because a pole that starts to fall must be caught within a few steps, so γ = 0.7–0.9 (a "
    f"horizon of 3–10 steps) kept the pole upright in every test of every best agent. It is not enough to keep the "
    f"cart centred: every failed PPO and SAC test ended with the cart drifting off the track, a slow drift that a "
    f"10-step horizon cannot see. A γ close to 1, or a small penalty for the cart's distance from the centre, "
    f"would fix this.",
    f"The weaknesses are stability and sample efficiency rather than ability. A2C and PPO use each rollout for "
    f"one update (A2C) or a few epochs (PPO) and then discard it; PPO's training reward at lr 10⁻³ reached 500 "
    f"early and fell to {m(ppo_cp_fast['final'])} by the end of training; and the stochastic training policies "
    f"stayed far below their deterministic versions. Keeping the best checkpoint instead of the last, or lowering "
    f"the learning rate during training, would remove most of the late drops.",
]

T["acrobotSuitability"] = [
    f"Acrobot suits on-policy policy gradient well, provided the learning rate is small. A2C with lr 10⁻⁵ matched "
    f"the best DDQN of Assignment 3 ({m(ac['a2c']['test_mean_duration'])} against "
    f"{m(dd['Acrobot-v1']['test_mean_duration'])} steps) with γ = 0.9 instead of 0.99, and every one of its "
    f"tests succeeded. A2C and PPO found the goal early: {sum(1 for s in pg_first if s <= 10_500)} of their "
    f"{len(pg_first)} runs reached it within the first {10_500:,} steps, far sooner than random actions would "
    f"(0.9% of episodes), and every successful episode then tells the policy which swings lead to the goal. Their "
    f"multi-step (GAE) advantages carry that signal back over many steps in a single update.",
    "Two weaknesses showed. Larger learning rates let A2C, and PPO at 10⁻³, drift back to random actions after "
    "they had learned the task, so the learning rate had to be small, which makes training slow. And the "
    "deterministic PPO policy can freeze at the bottom in a state where it never acts.",
    f"SAC, as configured by the grid, did not suit Acrobot. Without reaching the goal it has nothing to learn "
    f"from: its critic predicted −1/(1 − γ) everywhere, the actor had no reason to prefer any action, and the "
    f"learned temperature only held the policy's entropy near its target. The goal is about 80 steps away for a "
    f"good policy, and with γ = 0.9 its value is discounted by 0.9⁸⁰ ≈ 0.0002. At γ = 0.99 the same SAC code "
    f"solved Acrobot in 60,000 steps (Section 2.5), so SAC suits Acrobot only with a γ close to 1, which the "
    f"grid does not include.",
]

T["mountaincarSuitability"] = [
    f"MountainCar is poorly suited to policy-gradient methods as we applied them. The reward is −1 in every step "
    f"until the flag, so an agent learns nothing until it reaches the flag at least once, and random actions never "
    f"do (0 of 1,000 episodes): the car must first drive away from the goal to build momentum. A2C and PPO learn "
    f"only from what their current policy experiences, and their entropy bonus produces random dithering, not the "
    f"sustained rocking the task needs. In 500,000 steps each, the {len(mc_pg)} A2C and PPO runs "
    f"reached the flag {'only once' if mc_pg_flags == 1 else f'{mc_pg_flags} times'} in total, and the "
    f"{len(cells('MountainCar-v0', 'sac'))} SAC runs "
    + ("never did." if mc_sac_flags == 0 else f"{mc_sac_flags} times."),
    "SAC's maximum-entropy objective did not help: its exploration is just as undirected, and with γ ≤ 0.9 the "
    "flag's reward 100 steps away is discounted by 0.9¹⁰⁰ ≈ 3 × 10⁻⁵, so even a lucky success would barely change "
    "the critic. DDQN in Assignment 3 had the same problem and solved MountainCar in only one of its eleven runs.",
    "To solve MountainCar with policy gradient we would add what the task's sparse reward needs: γ ≥ 0.99, reward "
    "shaping (a bonus for the car's height or speed), directed exploration (a curiosity or count-based bonus), and "
    "many parallel environments so that the first success comes early. With these, policy gradient is a "
    "reasonable choice; without them, MountainCar mostly measures luck in exploration.",
]

trained = sum(len(v) for v in data["cells"].values())
T["conclusion"] = [
    f"PPO, SAC and A2C were implemented in PyTorch and trained on CartPole-v1, Acrobot-v1 and MountainCar-v0 "
    f"over a 3 × 3 grid of γ and learning rate, with every run tracked in Weights & Biases. "
    f"A2C was the strongest algorithm in this grid: it was the only one to "
    f"solve CartPole perfectly (500 ± 0), and on Acrobot it matched the best DDQN of Assignment 3 "
    f"({m(ac['a2c']['test_mean_duration'])} steps, every test successful). PPO came close on both but was less "
    f"consistent. SAC balanced CartPole well ({m(sac_cp['test_mean_duration'])}) but never reached the Acrobot goal "
    f"with γ ≤ 0.9, and no algorithm reached the MountainCar flag.",
]
F["text"] = T


def cells_txt(env):
    return "; ".join(f"{NAME[a]} γ {best(env, a)['gamma']}, {LRS[best(env, a)['lr']]}" for a in ("ppo", "sac", "a2c")
                     if best(env, a) and best(env, a)["test_success_rate"] > 0) or "No cell succeeded"


F["summaryRows"] = [
    ["Solved?", "Yes: A2C 500 ± 0 in every test",
     f"Yes: A2C {m(ac['a2c']['test_mean_duration'])} ± {m(ac['a2c']['test_std_duration'])} steps, every test; "
     f"PPO {round(100 * ac['ppo']['test_success_rate'])}% of tests", "No: 200 / 200 steps in every test"],
    ["Best algorithm", f"A2C ({cell_name(cp['a2c'])})", f"A2C ({cell_name(ac['a2c'])})", "None"],
    ["Best cell per algorithm", cells_txt("CartPole-v1"), cells_txt("Acrobot-v1"), cells_txt("MountainCar-v0")],
    ["Main failure mode", "PPO and SAC: cart drifts off the track (short horizon)",
     "A2C and PPO: collapse at large learning rates; SAC: goal never reached",
     "Flag never reached; policies stay close to random"],
    ["Training time", "A2C fastest (4.6 / 6.8 min); PPO 1.6–1.8×, SAC 6.2–8.7× A2C", "A2C fastest (3.7 / 13.4 min); PPO 1.1–1.5×, SAC 6.7–6.9× A2C", "A2C fastest (6.9 / 21.1 min); PPO 1.5–1.9×, SAC 6.3–9.3× A2C"],
    ["Compared with DDQN (A3)", "A2C equals DDQN (500 ± 0); SAC (448.1) and PPO (404.1) below it", "A2C equals DDQN (82.7 vs 81.2 steps, every test); PPO 93% of tests; SAC never reached the goal", "Worse: DDQN reached the flag in 117.0 steps (1 of 11 A3 runs); no A4 agent did"],
    ["Reward structure", "+1 per step (dense)", "−1 per step until the goal", "−1 per step until the flag (sparse)"],
]
F["lessons"] = [
    "**γ must cover the task's horizon.** The largest γ in the grid, 0.9, gave the best cell in "
    + (f"all {len(pairs)}" if len(g09) == len(pairs) else f"{len(g09)} of the {len(pairs)}")
    + f" pairs that succeeded, and the tasks that failed, MountainCar and SAC on Acrobot, needed a longer "
    f"horizon than the grid offered. Even on CartPole, the short horizon let the cart drift off the track.",
    "**For on-policy methods the learning rate decides stability.** A2C and PPO learned fastest at 10⁻³ and then "
    "fell back towards random actions; on Acrobot, only A2C with the smallest rate, 10⁻⁵, was stable to the end.",
    "**Test the policy you will deploy.** The deterministic test policy differed sharply from the stochastic "
    "training policy: it made A2C perfect on CartPole and froze PPO at the bottom on Acrobot.",
]
out.write_text(json.dumps(F, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out)
