// Assignment 4 report content. Tables are filled from charts/a4/report_data.json and the text of
// Alaa's sections from facts.json (make_facts.py), so rebuilding after more grid cells arrive updates
// them. Loaded by build_report.js, with process.argv[3] = repository folder.
const fs = require("fs");
const path = require("path");

const repo = process.argv[3];
const data = JSON.parse(fs.readFileSync(path.join(repo, "charts/a4/report_data.json"), "utf8"));
const untrained = JSON.parse(fs.readFileSync(path.join(repo, "charts/a4/untrained_baseline.json"), "utf8"));
const extra = JSON.parse(fs.readFileSync(path.join(__dirname, "facts.json"), "utf8"));

const ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"];
const ALGOS = ["ppo", "sac", "a2c"];
const NAME = { ppo: "PPO", sac: "SAC", a2c: "A2C" };
const GAMMAS = [0.5, 0.7, 0.9], LRS = [1e-3, 1e-4, 1e-5];
const LR = { 0.001: "10⁻³", 0.0001: "10⁻⁴", 0.00001: "10⁻⁵", 0.0003: "3×10⁻⁴" };
const A_FIVE = new Set(["CartPole-v1|ppo", "CartPole-v1|a2c", "Acrobot-v1|sac", "MountainCar-v0|ppo", "MountainCar-v0|a2c"]);

const minus = (s) => s.replace(/^-/, "−");
const f = (x, d = 1) => minus(Number(x).toFixed(d));
const pm = (m, s, d = 1) => `${f(m, d)} ± ${f(s, d)}`;
const pct = (x) => `${Math.round(100 * x)}%`;
const lr = (x) => LR[x] || String(x);
const cellNo = (g, l) => GAMMAS.indexOf(g) * 3 + LRS.indexOf(l) + 1;
const owner = (env, algo, cell) => (cell <= (A_FIVE.has(`${env}|${algo}`) ? 5 : 4) ? "Asmahan" : "Alaa");
const cells = (env, algo) => data.cells[`${env}|${algo}`] || [];
const cell = (env, algo, g, l) => cells(env, algo).find((c) => c.gamma === g && c.lr === l);
const best = (env, algo) => data.best[`${env}|${algo}`];
const complete = (env, algo) => cells(env, algo).length === 9;
const ddqn = (env) => data.ddqn[env];

function gridTable(env, unit) {
  const rows = [];
  for (const algo of ALGOS) {
    for (const g of GAMMAS) {
      rows.push([NAME[algo], String(g), ...LRS.map((l) => {
        const c = cell(env, algo, g, l);
        if (c) return `${pm(c.test_mean_reward, c.test_std_reward)} (${pct(c.test_success_rate)})`;
        return `*pending (${owner(env, algo, cellNo(g, l))})*`;
      })]);
    }
  }
  return { table: { caption: `${env}: mean test reward ± std over 100 episodes, with the test success rate, for every grid cell${unit}`,
    widths: [1, 0.8, 2.2, 2.2, 2.2], header: ["Algorithm", "γ", "lr = 10⁻³", "lr = 10⁻⁴", "lr = 10⁻⁵"], rows } };
}

const memberOf = (env, algo, b) => owner(env, algo, cellNo(b.gamma, b.lr));
// Section 3: which cell won and its reward; Section 5.5: the test durations of the same models.
function bestRows(kind) {
  const rows = [];
  for (const env of ENVS) {
    for (const algo of ALGOS) {
      const b = best(env, algo);
      const name = NAME[algo] + (complete(env, algo) ? "" : "*");
      if (!b) { rows.push([env, name, "*pending*", "", "", ""]); continue; }
      rows.push(kind === "cell"
        ? [env, name, `γ ${b.gamma}, lr ${lr(b.lr)}`, memberOf(env, algo, b), pm(b.test_mean_reward, b.test_std_reward), pct(b.test_success_rate)]
        : [env, name, pm(b.test_mean_duration, b.test_std_duration), f(b.test_min_duration, 0), f(b.test_max_duration, 0), pct(b.test_success_rate)]);
    }
    const d = ddqn(env);
    rows.push(kind === "cell"
      ? [env, "DDQN (A3 best)", `γ ${d.gamma}, lr ${lr(d.lr)}`, "Assignment 3", `${f(d.test_mean_reward)} ± ${f(d.test_std_duration)}`, pct(d.test_success_rate)]
      : [env, "DDQN (A3 best)", pm(d.test_mean_duration, d.test_std_duration), f(d.test_min_duration, 0), f(d.test_max_duration, 0), pct(d.test_success_rate)]);
  }
  return rows;
}

const missing = ENVS.flatMap((e) => ALGOS.map((a) => 9 - cells(e, a).length)).reduce((a, b) => a + b, 0);
const trained = 81 - missing;
const B = (env, algo) => best(env, algo) || {};
const F = extra; // hand-checked facts from the training curves (facts.json)

module.exports = {
  cover: {
    assignment: "Assignment 4",
    title: "Policy Gradient Methods: A2C, PPO and SAC",
    subtitle: "with Weights & Biases Experiment Tracking",
    submittedTo: "Submitted to: Dr. Ayman AboElHassan",
    students: [["Alaa Haytham Mahmoud Abdelaziz", "1220116"], ["Asmahan Ibrahim Yusuf Albitar", "1220165"]],
    date: "December 2026",
  },
  blocks: [
    // ---------------------------------------------------------------- 1
    { h1: "1. Introduction" },
    { p: "This report presents three policy-gradient algorithms implemented in PyTorch: Proximal Policy Optimization (PPO) [2], Soft Actor-Critic (SAC) [3] in its discrete-action form [4], and Advantage Actor-Critic (A2C) [1] as the bonus algorithm. All three were trained on the three classic control environments from Gymnasium [6] used in Assignment 3: CartPole-v1, Acrobot-v1 and MountainCar-v0. All experiments were tracked with Weights & Biases (W&B) [7]." },
    { p: "As required, the discount factor γ ∈ {0.5, 0.7, 0.9} and the learning rate ∈ {10⁻³, 10⁻⁴, 10⁻⁵} were tuned with a full grid search: 9 combinations for each algorithm and environment, 81 training runs in total, split between the two team members. Each trained agent was tested over 100 episodes, and the best model of each algorithm on each environment was recorded in action with Gymnasium's RecordVideo wrapper. The report answers the assignment questions for each environment and compares the results with the DDQN results of Assignment 3." },
    ...(missing ? [{ todo: { who: "both of us (remove this box when done)", text: `This draft contains ${trained} of the 81 grid runs. The ${missing} cells marked *pending* in the tables are Asmahan's. When her run folders are in assignment4/grid/, run \`python export_a4.py\`, \`python make_charts_a4.py\` and \`python evaluate_best.py --all --wandb\`, then rebuild this document as described in report/build/README.md: every table and figure updates, and the best model of a pair marked * may change. Rebuild before writing in this document, because a rebuild replaces the whole file.` } }] : []),
    { table: { caption: "Project deliverables and links", widths: [2, 3], leftFirst: true, header: ["Deliverable", "Location"], rows: [
      ["W&B project (all grid runs, best models, videos)", "[CMPS458-A4-Actor-Critic](https://forge.coreweave.com/wandb/alaa-abdelaziz04-cairo-university/CMPS458-A4-Actor-Critic)"],
      ["W&B report (experiment charts)", F.wandbReport ? `[CMPS458 Assignment 4: A2C, PPO and SAC](${F.wandbReport})` : "*link added after the W&B report is published*"],
      ["GitHub repository (Gymnasium script, A2C/PPO/SAC models)", "[github.com/AlaaHaytham58/DQN-DDQN-implementation](https://github.com/AlaaHaytham58/DQN-DDQN-implementation)"],
      ["Videos of the best model per environment and algorithm", "videos/assignment4/ in the repository, and group *best* in W&B"],
      ["Report figures and result tables", "charts/a4/ and results/a4_*.csv in the repository"],
    ] } },

    // ---------------------------------------------------------------- 2
    { h1: "2. Implementation and Experimental Setup", newPage: true },
    { h2: "2.1 Algorithms and Network Architecture" },
    { p: "A2C and PPO share the same actor-critic model and the same rollout code; they differ only in how a collected rollout is turned into updates. SAC, which is off-policy, is described separately in Section 2.1.1." },
    { bullets: [
      "**Networks:** the actor and the critic are two separate MLPs, each with two hidden layers of 128 Tanh units. The actor outputs one logit per action, and a categorical distribution over these logits is the policy π(a|s); the critic outputs a single state value V(s). During training the action is sampled from π; at test time the most probable action is taken (Section 2.2).",
      "**Rollout buffer:** the agent interacts with one environment and stores, for every step, the observation, the action, its log-probability, the reward, the critic's value and whether the episode terminated or was truncated. A rollout is 32 steps for A2C and 1,024 steps for PPO; it is used for the update(s) and then discarded, because both methods are on-policy.",
      "**Advantages (GAE [5]):** with the TD error δₜ = rₜ + γ (1 − terminatedₜ) V(sₜ₊₁) − V(sₜ), the advantage is Âₜ = δₜ + γλ Âₜ₊₁ with λ = 0.95, summed backwards through the rollout and restarted at every episode boundary. The critic is trained towards the returns Rₜ = Âₜ + V(sₜ).",
      "**Termination versus truncation:** a real termination (the pole falls, the goal is reached) has no future, so its next value is zero. An episode cut by the time limit (500 or 200 steps) did not really end, so its last step is bootstrapped with the critic's value of the final observation. Treating truncation as termination would teach the critic that every state near the time limit is worth nothing.",
      "**A2C update:** one gradient step per 32-step rollout on the loss −Âₜ log π(aₜ|sₜ) + 0.5 (Rₜ − V(sₜ))² − 0.01 H(π(·|sₜ)), averaged over the rollout, with the gradient norm clipped to 0.5. The entropy bonus H keeps the policy from becoming deterministic too early.",
      "**PPO update [2]:** each 1,024-step rollout is reused for 10 epochs of minibatches of 64, with normalised advantages. The probability ratio ρₜ = π(aₜ|sₜ) / π_old(aₜ|sₜ) enters the clipped objective −min(ρₜÂₜ, clip(ρₜ, 1 − 0.2, 1 + 0.2) Âₜ), which stops the policy from moving far from the one that collected the data; the value loss, entropy bonus and gradient clipping are the same as in A2C.",
    ] },
    { p: "Table 2 lists every setting that was kept fixed across the grid." },
    { h3: "2.1.1 Soft Actor-Critic for discrete actions" },
    { p: "SAC is off-policy: every transition goes into a replay buffer of 100,000 transitions, and after 1,000 uniformly random warm-up steps the networks are updated once per environment step from minibatches of 128. Two critics Q₁ and Q₂ output the soft Q-value of every action at once, and the smaller of the two is used in the target to limit overestimation, as in Double DQN. Target copies of the critics follow them by Polyak averaging with τ = 0.005, as in our Assignment 3 DDQN." },
    { p: "Because the actions are discrete, the actor outputs a probability for every action and every expectation over actions is computed exactly instead of being sampled [4]:" },
    { bullets: [
      "**Critic target:** y = r + γ (1 − terminated) Σₐ′ π(a′|s′) [min(Q₁′, Q₂′)(s′, a′) − α log π(a′|s′)], with loss (Q₁(s, a) − y)² + (Q₂(s, a) − y)².",
      "**Actor loss:** Σₐ π(a|s) [α log π(a|s) − min(Q₁, Q₂)(s, a)], which maximises the expected Q-value plus α times the policy's entropy.",
      "**Temperature:** α is learned so that the policy entropy stays near a target of 0.7·log|A| (Section 2.5 explains the choice), and is capped at 10 so that it cannot overflow (Section 2.5).",
      "**Grid hyperparameters:** γ enters the critic target, and the grid learning rate is used by the actor, the critics and α alike, so \"learning rate\" means one value for every algorithm.",
      "**Episode ends:** only real terminations stop the bootstrap; an episode cut by the time limit is still bootstrapped, as in A2C and PPO.",
      "**Logging:** update metrics (losses, α, entropy, mean Q) are averaged over 1,000 environment steps before they are sent to W&B, so logging does not slow training down.",
    ] },
    { table: { caption: "Algorithm settings that were kept fixed in every run", widths: [2.2, 2, 2, 2.4], leftFirst: true,
      header: ["Setting", "A2C", "PPO", "SAC"], rows: [
        ["Networks", "Actor and critic MLPs, 2 × 128 Tanh", "Actor and critic MLPs, 2 × 128 Tanh", "Actor and twin critics, 2 × 128 ReLU"],
        ["Data per update", "32-step rollout, 1 update", "1,024-step rollout, 10 epochs × minibatch 64", "Replay buffer 100,000, minibatch 128, 1 update per step"],
        ["Advantage / target", "GAE, λ = 0.95", "GAE, λ = 0.95, normalised", "Soft target from min(Q₁, Q₂) of the target critics (τ = 0.005)"],
        ["Policy regularisation", "Entropy bonus 0.01", "Clip ε = 0.2, entropy bonus 0.01", "Learned α (start 1, at most 10), target entropy 0.7·log|A|"],
        ["Other", "Value coef. 0.5, gradient clip 0.5", "Value coef. 0.5, gradient clip 0.5", "1,000 random warm-up steps"],
        ["Optimiser", "Adam, grid learning rate", "Adam, grid learning rate", "Adam, grid learning rate for actor, critics and α"],
      ] } },

    { h2: "2.2 Training, Testing and Recording Procedure" },
    { bullets: [
      "**Training budget:** a fixed number of environment steps per environment, the same for all three algorithms: 200,000 for CartPole-v1, 300,000 for Acrobot-v1 and 500,000 for MountainCar-v0. A fixed step budget makes the algorithms directly comparable.",
      "**Testing:** 100 episodes per trained agent with the deterministic policy, which takes the most probable action in each state. The test episodes use the fixed seeds 10000–10099, so every agent faces the same 100 initial states. The duration and reward of every test episode are logged to W&B.",
      "**Recording:** one episode of the best model of each algorithm on each environment, recorded with RecordVideo and uploaded to W&B (Section 2.4 defines \"best\").",
      "**Checkpoint:** the model at the end of training is the one tested. No early stopping or best-checkpoint selection was used, so a collapse late in training shows in the test results.",
      "**Seed:** one random seed (0) per configuration, as in Assignment 3.",
    ] },
    { table: { caption: "Hardware and software", widths: [1.6, 4], leftFirst: true, header: ["Item", "Value"], rows: [
      ["Alaa's laptop", "Intel Core i7-12700H (14 cores, 20 threads), 16 GB RAM, CPU only, Windows 11"],
      ["Asmahan's laptop", "AMD Ryzen 7 7730U (8 cores, 16 threads), 16 GB RAM, CPU only, Windows 11"],
      ["Software", `Python ${F.versions.python} (Alaa) and Python 3.14 (Asmahan), PyTorch ${F.versions.torch} (CPU), Gymnasium ${F.versions.gymnasium}, W&B ${F.versions.wandb}`],
      ["Parallel runs", "Each run is a separate single-threaded process (OMP_NUM_THREADS = 1). On Alaa's laptop 4 to 10 runs (mostly 6) trained at the same time; Asmahan's 38 runs trained in one batch of 12 parallel runs. Wall-clock training times therefore include competition for the CPU."],
    ] } },

    { h2: "2.3 Environments" },
    { table: { caption: "The three Gymnasium environments", widths: [1.6, 1.1, 1.0, 1.4, 1.1, 2.3], leftFirst: true,
      header: ["Environment", "Observation", "Actions", "Reward", "Time limit", "Success in a test episode"], rows: [
        ["CartPole-v1", "4 values", "2", "+1 per step", "500 steps", "Pole balanced for all 500 steps"],
        ["Acrobot-v1", "6 values", "3", "−1 per step", "500 steps", "Free end swung above the target height"],
        ["MountainCar-v0", "2 values", "3", "−1 per step", "200 steps", "Car reaches the flag"],
      ] } },
    { p: "The episode duration therefore means different things: longer is better in CartPole, while shorter is better in Acrobot and MountainCar, where an episode ends early only when the goal is reached. The reward and the duration carry the same information: in CartPole the reward equals the duration, and in Acrobot and MountainCar it is minus the duration (plus one in Acrobot when the goal is reached)." },
    { p: `As a reference point, an untrained actor-critic network scores ${pm(untrained["CartPole-v1|actor_critic"].test_mean_duration, untrained["CartPole-v1|actor_critic"].test_std_duration)} on CartPole-v1 (an untrained SAC actor ${f(untrained["CartPole-v1|sac"].test_mean_duration)}) and fails every test episode on Acrobot-v1 (−500) and MountainCar-v0 (−200). A CartPole result close to these values means the agent learned little. Uniformly random actions reach the Acrobot goal in only 0.9% of episodes (9 of 1,000) and the MountainCar flag in none of 1,000.` },

    { h2: "2.4 Hyperparameter Grid and Model Selection" },
    { p: "For each algorithm and environment, all 9 combinations of γ ∈ {0.5, 0.7, 0.9} and learning rate ∈ {10⁻³, 10⁻⁴, 10⁻⁵} were trained with every other setting fixed (Table 2). This is a full grid search: unlike the one-at-a-time study of Assignment 3, it also shows how γ and the learning rate interact. The cells are numbered with γ as the outer loop, so cell 1 is (0.5, 10⁻³) and cell 9 is (0.9, 10⁻⁵)." },
    { table: { caption: "Who trained which grid cells (cell 1 = γ 0.5, lr 10⁻³ … cell 9 = γ 0.9, lr 10⁻⁵)", widths: [1.6, 1, 1.6, 1.6], leftFirst: true,
      header: ["Environment", "Algorithm", "Asmahan", "Alaa"], rows: ENVS.flatMap((e) => ALGOS.map((a) => {
        const five = A_FIVE.has(`${e}|${a}`);
        return [e, NAME[a], five ? "1–5" : "1–4", five ? "6–9" : "5–9"];
      })) } },
    { p: "Asmahan trained 41 runs and Alaa 40. MountainCar SAC cells 1–3 belong to Asmahan's share but were trained on Alaa's laptop." },
    { p: "The best model of each algorithm on each environment is the run with the highest mean test reward over the 100 test episodes. Ties, which are common when every agent fails, are broken by the smaller standard deviation of the test duration, then by the higher training reward over the last 10% of episodes, and finally by the higher peak of the 20-episode mean training reward." },

    { h2: "2.5 Preliminary Runs" },
    { p: "Before the grid, a few short runs fixed the settings that are not part of the grid. They are not part of the 81 runs and are reported here only because they explain choices that affect the results." },
    { bullets: [
      "**A2C entropy bonus:** with the default bonus of 0.01, A2C on Acrobot-v1 (γ 0.9, learning rate 10⁻³) learned within the first 100 episodes, then its policy drifted back to uniformly random actions (entropy log 3 = 1.099) and stopped reaching the goal. Removing the bonus prevented this on Acrobot-v1 (−153, every test successful) but broke CartPole-v1 (test 125 instead of 500), so the default of 0.01 was kept for every run.",
      "**SAC target entropy:** with the usual target of 0.98·log|A| [4], the temperature α grew without bound on CartPole-v1 (above 10⁶) and the policy stayed close to uniformly random, although its deterministic test policy still scored 388 after 50,000 steps. A target of 0.7·log|A| kept α stable (below 1) and scored 334, so it was chosen for its stability, not for the highest score; 0.5·log|A| was worse (125).",
      "**SAC implementation check:** at γ = 0.99, outside the assignment grid, SAC solved CartPole-v1 (500 ± 0 after 50,000 steps) and Acrobot-v1 (−83 ± 14, every test successful, after 60,000 steps). This confirms that the SAC failures at γ ≤ 0.9 reported below come from the discount factor, not from the implementation.",
      `**SAC temperature cap:** the first MountainCar SAC run at γ 0.9, lr 10⁻³ collapsed to a deterministic policy (entropy ${F.divergence.entropy}). Its entropy gradient then vanished, α kept rising to ${F.divergence.alpha}, and the critic targets overflowed to NaN after ${F.divergence.steps} steps. α was therefore capped at 10. No other SAC grid run ever had α above its starting value of 1, and 300 updates with and without the cap gave bit-identical weights, so the cap changes only that run, which was trained again. In the rerun α again rose to the cap as the policy became deterministic, but the run finished normally and, like every MountainCar SAC run, never reached the flag.`,
    ] },

    // ---------------------------------------------------------------- 3
    { h1: "3. Grid Search Results", newPage: true },
    { p: `Tables 6–8 list the test result of every grid cell and Figure 1 shows the same numbers as heatmaps. ${missing ? "Cells marked *pending* had not been trained yet when this draft was built." : ""}` },
    { figure: { path: "charts/a4/hyperparameter_heatmaps.png", caption: "Mean test reward of every γ × learning-rate cell. Each row of panels is one environment and shares one colour scale; darker is better.", width: 6.2 } },
    gridTable("CartPole-v1", " (higher is better)"),
    gridTable("Acrobot-v1", " (higher is better; −500 = goal never reached)"),
    gridTable("MountainCar-v0", " (higher is better; −200 = flag never reached)"),
    ...F.text.gridPatterns.map((p) => ({ p })),
    { table: { caption: "Best model of each algorithm on each environment (rule of Section 2.4), with the best DDQN of Assignment 3", widths: [1.6, 1.4, 1.8, 1.3, 1.6, 1], leftFirst: true,
      header: ["Environment", "Algorithm", "Best cell", "Assigned to", "Test reward", "Success"], rows: bestRows("cell") } },
    ...(ENVS.some((e) => ALGOS.some((a) => !complete(e, a))) ? [{ p: "* Some of the 9 cells of this pair are still pending, so its best model may change." }] : []),
    { figure: { path: "charts/a4/test_reward.png", caption: "Mean test reward ± std of the best model per algorithm; the hatched bar is the best DDQN of Assignment 3", width: 6.2 } },
    { figure: { path: "charts/a4/success_rate.png", caption: "Test success rate of the best model per algorithm, out of 100 episodes", width: 6.2 } },

    // ---------------------------------------------------------------- 4 (Asmahan)
    { h1: "4. Question 1.1: Training Time and Performance", newPage: true },
    { q: "Question 1.1: For each of the classical environments, what is the difference between the RL models in terms of training time and performance?" },
    { p: "Every run had the same budget of environment steps (Section 2.2), so the training time measures what each algorithm costs per step. Times can only be compared within one laptop: Asmahan's laptop was slower and ran 12 jobs at a time, Alaa's ran 4–10. Table 10 therefore gives both: Asmahan's runs (cells with γ 0.5 and 0.7, all trained in one batch) and Alaa's γ = 0.9 runs. The order of the three algorithms is the same on both laptops and in every environment; the training time of every run is plotted in charts/a4/train_time.png and logged in W&B." },
    { table: { caption: "Mean wall-clock training time per run in minutes, with the ratio to A2C on the same laptop", widths: [1.6, 1.2, 1.7, 1.7], leftFirst: true,
      header: ["Environment", "Algorithm", "Asmahan (γ 0.5–0.7)", "Alaa (γ 0.9)"], rows: [
        ["CartPole-v1", "A2C", "6.8", "4.6"],
        ["CartPole-v1", "PPO", "12.0 (1.8×)", "7.3 (1.6×)"],
        ["CartPole-v1", "SAC", "59.2 (8.7×)", "28.7 (6.2×)"],
        ["Acrobot-v1", "A2C", "13.4", "3.7"],
        ["Acrobot-v1", "PPO", "19.5 (1.5×)", "4.2 (1.1×)"],
        ["Acrobot-v1", "SAC", "90.1 (6.7×)", "25.5 (6.9×)"],
        ["MountainCar-v0", "A2C", "21.1", "6.9"],
        ["MountainCar-v0", "PPO", "31.5 (1.5×)", "12.8 (1.9×)"],
        ["MountainCar-v0", "SAC", "132.5 (6.3×, one run)", "64.4 (9.3×)"],
      ] } },
    { p: "The cost follows from how many gradient updates each algorithm makes per environment step. A2C makes one small update per 32 steps (6,250 updates in CartPole's 200,000 steps). PPO makes 160 minibatch updates per 1,024 steps (about 31,000), but its updates are cheap next to stepping the environment and running the networks, so it costs only 1.1–1.9× as much as A2C. SAC makes one update per environment step (about 199,000), each through an actor, two critics and two target critics on a minibatch of 128, so it takes 6–9× as long as A2C. On Asmahan's laptop, where all runs of an algorithm shared the same load, times within one algorithm and environment varied by less than 10% (for example 87–94 minutes for Acrobot SAC); on Alaa's laptop the load changed, and MountainCar SAC took between 37 and 81 minutes." },
    { h2: "4.1 CartPole-v1" },
    { p: "**Time:** A2C is the fastest (4.6 minutes on Alaa's laptop), PPO takes 1.6–1.8× and SAC 6.2–8.7× as long. **Performance:** A2C is also the best: its best agent balanced the pole for all 500 steps in every test, and 4 of its 9 cells succeeded in at least half of their tests, including γ 0.5, lr 10⁻³ with a perfect 500 ± 0 as well. SAC's best agent (448.1, 45% of tests at 500) was second, but all three of its γ = 0.5 cells scored between 108 and 239, close to an untrained network (175.7). PPO's best agent scored 404.1 and none of its cells reached 500 in more than 26% of tests. On CartPole the cheapest algorithm was therefore also the best one, and SAC's 6–9× higher cost bought a result below A2C's." },
    { h2: "4.2 Acrobot-v1" },
    { p: "**Time:** A2C and PPO cost about the same (3.7 and 4.2 minutes on Alaa's laptop), while SAC took 6.7–6.9× as long as A2C, about 90 minutes per run on Asmahan's laptop. **Performance:** A2C produced the best single agent (82.7 ± 8.6 steps, every test successful), but only 2 of its 9 cells succeeded in at least half of their tests: at larger learning rates it learned and then collapsed (Section 5.2). PPO was the most robust: 8 of its 9 cells reached the goal in some tests and 4 in at least half, among them γ 0.5, lr 10⁻⁴, which succeeded in all 100 tests (127.4 steps on average) despite its short horizon. SAC, the most expensive, never reached the goal in any test of any cell." },
    { h2: "4.3 MountainCar-v0" },
    { p: "**Time:** MountainCar has the largest budget (500,000 steps), so every algorithm took longest here: A2C 6.9 and PPO 12.8 minutes on Alaa's laptop, and SAC 6.3–9.3× as long as A2C, up to 132.5 minutes for the one SAC run on Asmahan's laptop. **Performance:** no agent of any algorithm reached the flag in any test episode, so all three score −200 ± 0, and the training time bought nothing. The best models of this environment are chosen only by tie-breakers (Section 2.4) and do not rank the algorithms." },
    { h2: "4.4 Answer to Question 1.1" },
    { p: "**Answer:** in training time the ranking is the same in every environment and on both laptops: A2C is the fastest, PPO costs 1.1–1.9× as much and SAC 6–9× as much, because SAC makes a gradient update at every environment step while A2C and PPO update once per rollout. In performance, A2C gave the best agent on CartPole (500 ± 0) and on Acrobot (82.7 steps, every test successful), PPO was close to it and the most robust across the Acrobot grid, and SAC was competitive only on CartPole (448.1) and failed on Acrobot. No algorithm solved MountainCar. Within this grid, more training time did not buy better performance: the cheapest algorithm, A2C, was the best, and the most expensive, SAC, was the weakest. SAC's cost is per step, not per result: at γ = 0.99, outside the grid, it solved CartPole in 50,000 steps and Acrobot in 60,000 (Section 2.5), a quarter or less of the budget used here, so with a suitable γ it would need fewer steps than A2C and PPO, though each step stays more expensive." },

    // ---------------------------------------------------------------- 5 (Alaa)
    { h1: "5. Question 1.2: Stability of the Trained Agents", newPage: true },
    { q: "Question 1.2: How stable are the trained agents? Show with test episode duration figures." },
    { p: "Figures 4–6 show the duration of each of the 100 test episodes for the best model of each algorithm, with the best DDQN agent of Assignment 3 as a dashed grey reference. A stable agent gives a flat line at a good value: 500 in CartPole, and as few steps as possible in Acrobot and MountainCar. A flat line at the time limit (500 in Acrobot, 200 in MountainCar) is not stability but consistent failure." },
    { h2: "5.1 CartPole-v1" },
    { figure: { path: "charts/a4/test_duration_cartpole.png", caption: "CartPole-v1: duration of each test episode for the best model per algorithm (higher is better)", width: 6.2 } },
    ...F.text.cartpoleStability.map((p) => ({ p })),
    { h2: "5.2 Acrobot-v1" },
    { figure: { path: "charts/a4/test_duration_acrobot.png", caption: "Acrobot-v1: duration of each test episode for the best model per algorithm (lower is better; 500 = goal not reached)", width: 6.2 } },
    ...F.text.acrobotStability.map((p) => ({ p })),
    { h2: "5.3 MountainCar-v0" },
    { figure: { path: "charts/a4/test_duration_mountaincar.png", caption: "MountainCar-v0: duration of each test episode for the best model per algorithm (lower is better; 200 = flag not reached)", width: 6.2 } },
    ...F.text.mountaincarStability.map((p) => ({ p })),
    { h2: "5.4 Stability Across the Grid" },
    { figure: { path: "charts/a4/stability.png", caption: "Standard deviation of the 100 test durations of every trained grid cell. Hollow markers are agents that failed every test, whose standard deviation of 0 means consistent failure.", width: 6.2 } },
    ...F.text.gridStability.map((p) => ({ p })),
    { h2: "5.5 Summary of Test Stability" },
    { table: { caption: "Test episode duration of the best model per algorithm over 100 episodes (cells as in Table 9)", widths: [1.6, 1.4, 1.8, 0.9, 0.9, 1], leftFirst: true,
      header: ["Environment", "Algorithm", "Mean ± std (steps)", "Min", "Max", "Success rate"], rows: bestRows("duration") } },
    { p: F.text.stabilityAnswer },

    // ---------------------------------------------------------------- 6 (Alaa)
    { h1: "6. Question 1.3: Suitability of Policy Gradient Methods", newPage: true },
    { q: "Question 1.3: Explain from your point of view how well-suited Policy Gradient is to solve this problem." },
    { h2: "6.1 CartPole-v1" }, ...F.text.cartpoleSuitability.map((p) => ({ p })),
    { h2: "6.2 Acrobot-v1" }, ...F.text.acrobotSuitability.map((p) => ({ p })),
    { h2: "6.3 MountainCar-v0" }, ...F.text.mountaincarSuitability.map((p) => ({ p })),

    // ---------------------------------------------------------------- 7-9 (Asmahan)
    { h1: "7. Question 2: Comparison with DDQN (Assignment 3)", newPage: true },
    { q: "Question 2: Compare the Policy Gradient results to the DDQN results from the previous assignment." },
    { p: "Table 9 and Figures 2–6 include the best DDQN agent of Assignment 3 as a reference. The comparison is not like for like: every Assignment 3 run used γ = 0.99, while the Assignment 4 grid stops at γ = 0.9, and the step budgets differ." },
    { bullets: [
      "**CartPole-v1:** DDQN and A2C are equal: both balanced the pole for all 500 steps in every test. SAC (448.1 ± 62.1) and PPO (404.1 ± 62.3) are below DDQN, and every one of their failed tests ended with the cart drifting off the track, a long-horizon failure that γ = 0.9 cannot see and γ = 0.99 can.",
      "**Acrobot-v1:** A2C matches DDQN: 82.7 ± 8.6 steps against 81.2 ± 9.8, with every test successful for both; the difference of 1.5 steps is well within the spread of either agent. PPO succeeded in 93% of tests (122.2 steps on average including the failures), so it is less reliable than DDQN. SAC never reached the goal at γ ≤ 0.9, but at γ = 0.99 the same SAC code scored −83 ± 14 with every test successful (Section 2.5), as good as DDQN.",
      "**MountainCar-v0:** DDQN is better: its batch-64 run reached the flag in every test (117.0 ± 22.8 steps), while no Assignment 4 agent reached it once. This DDQN result is itself fragile, as only 1 of the 11 Assignment 3 runs solved MountainCar, so both methods struggle with its sparse reward.",
    ] },
    { p: "**Answer:** the best policy-gradient agent equals the best DDQN on CartPole (A2C, 500 ± 0) and on Acrobot (A2C, 82.7 against 81.2 steps), even with a discount factor of only 0.9 instead of 0.99, but does worse on MountainCar, where none of them reached the flag. DDQN's advantage there comes from γ = 0.99 and its replay buffer, which keeps a rare success and learns from it many times; A2C and PPO use each experience once. The SAC runs at γ = 0.99 in Section 2.5 suggest that much of the remaining gap is the discount factor rather than the family of algorithm. The videos of both assignments' best agents are in videos/assignment3-best/ and videos/assignment4/." },
    { h1: "8. Question 3: Best Hyperparameters Compared with Assignment 3" },
    { q: "Question 3: Do the hyperparameter tuning results match the best hyperparameters used in the previous assignment? Describe your interpretation." },
    { table: { caption: "Best hyperparameters of Assignment 3 (DDQN) and Assignment 4 (best cell of each algorithm that succeeded)", widths: [1.6, 2.2, 3.2], leftFirst: true,
      header: ["Environment", "Assignment 3 (DDQN)", "Assignment 4"], rows: [
        ["CartPole-v1", "γ 0.99, lr 3×10⁻⁴", "A2C γ 0.9, lr 10⁻³; PPO γ 0.9, lr 10⁻⁴; SAC γ 0.9, lr 10⁻⁵"],
        ["Acrobot-v1", "γ 0.99, lr 10⁻³", "A2C γ 0.9, lr 10⁻⁵; PPO γ 0.9, lr 10⁻⁵"],
        ["MountainCar-v0", "γ 0.99, lr 10⁻³", "No cell succeeded"],
      ] } },
    { p: "**Discount factor:** the results agree in direction. In Assignment 3, γ = 0.99 was best everywhere; in Assignment 4 the largest γ in the grid, 0.9, gave the best cell in all 5 algorithm–environment pairs that succeeded. Both point the same way: these tasks need a long horizon. The values cannot match, because 0.99 is not in the Assignment 4 grid. The preference is weaker than \"best everywhere\" suggests, though: with the full grid, γ = 0.5 came within a few steps of the best cell twice (A2C on CartPole at lr 10⁻³, also 500 ± 0; PPO on Acrobot at lr 10⁻⁴, every test successful in 127.4 steps). With one seed per cell, several of these wins for γ = 0.9 are within run-to-run noise." },
    { p: "**Learning rate:** the results do not match. DDQN learned best at 10⁻³ on Acrobot and MountainCar and at 3×10⁻⁴ on CartPole, but the best Acrobot cells of A2C and PPO used 10⁻⁵, a hundred times smaller, and the best SAC cell on CartPole also used 10⁻⁵. Only A2C on CartPole preferred a large rate (10⁻³), close to DDQN's. The reason is how each method uses its data. DDQN learns from a replay buffer through a slowly moving target network, which damps each update. A2C and PPO update the policy directly from fresh and noisy on-policy rollouts, so a large step can push the policy back towards random actions, which is what happened to A2C and PPO at 10⁻³ on Acrobot (Section 5.2). SAC updates three networks at every step, so a small rate keeps its critic and temperature steady." },
    { p: "**Interpretation:** the best hyperparameters depend on the algorithm, not only on the environment. The need for a long horizon carries over from DDQN, because it is a property of the task; the best learning rate does not, because it is a property of how stable each method's update is. Tuning results from one family of algorithms should not be reused for another without searching again." },
    { h2: "8.1 Extra Experiment: SAC with γ = 0.99" },
    { p: "The assignment grid stops at γ = 0.9. To check whether this limit explains the SAC failures, the two SAC models trained at γ = 0.99 (Section 2.5) were tested again on the same 100 test episodes as the grid (seeds 10000–10099). This experiment is separate from the 81 grid runs and does not change their tables or best models." },
    { p: "**CartPole-v1:** SAC reached 500 ± 0 with every test successful after 50,000 steps. At the same learning rate of 0.001, γ = 0.9 scored 306.8, and the best grid cell scored 448.1 (45% of tests) after 200,000 steps." },
    { p: "**Acrobot-v1:** SAC scored −81.5 ± 12.2 with every test successful after 60,000 steps, close to the best DDQN of Assignment 3 (−80.2) and the best A2C (−81.7). Every SAC grid cell with γ ≤ 0.9 scored −500." },
    { figure: { path: "charts/a4/sac_gamma099.png", caption: "SAC test episode duration: best grid model against the extra run with γ = 0.99" } },
    { p: "**Interpretation:** the same SAC code succeeds once γ covers the length of the task. A reward 80 steps away keeps only 0.0002 of its value at γ = 0.9, but 0.45 at γ = 0.99. The SAC failure on Acrobot therefore comes from the short horizon and not from the implementation. Each result uses one seed." },

    { h1: "9. Limitations" },
    { bullets: [
      "**One seed per cell.** Every grid cell was trained once, with seed 0, so differences of a few steps or a few percent of tests are within run-to-run noise. Several \"best\" cells won by very small margins, for example PPO on CartPole (404.1 at γ 0.9 against 404.0 at γ 0.7).",
      "**The final checkpoint is tested.** An agent that learned and then collapsed late in training scores as a failure (A2C on Acrobot, PPO on CartPole). Keeping the best checkpoint would have given different, higher results.",
      "**The γ grid stops at 0.9.** This horizon is shorter than Acrobot and MountainCar need, so the failures of SAC on Acrobot and of every algorithm on MountainCar say more about the grid than about the algorithms; SAC solved both CartPole and Acrobot at γ = 0.99 (Section 2.5).",
      "**Tie-broken best models.** Where every cell failed (all of MountainCar, and SAC on Acrobot), the best model is chosen only by tie-breakers, so these best models and their videos do not rank the algorithms.",
      "**Training times are only roughly comparable.** The runs used two laptops of different speed, with different Python versions, and 4–12 runs shared each CPU, so wall-clock times include competition for the CPU. Only ratios within one laptop are meaningful (Section 4).",
      "**Fixed settings were not tuned.** The entropy bonus 0.01, the rollout lengths, SAC's target entropy 0.7·log|A| and its α cap were chosen in short preliminary runs (Section 2.5) and kept for every cell; other values could change the ranking.",
      "**One video per best model.** Each video shows a single episode; the 100-episode test statistics, not the video, measure performance.",
    ] },

    // ---------------------------------------------------------------- 10
    { h1: "10. Conclusion", newPage: true },
    ...F.text.conclusion.map((p) => ({ p })),
    { table: { caption: "Summary of results across environments", widths: [1.8, 2, 2, 2], leftFirst: true,
      header: ["Aspect", "CartPole-v1", "Acrobot-v1", "MountainCar-v0"], rows: F.summaryRows } },
    { p: "Three lessons hold across the environments:" },
    { numbered: F.lessons },
    { p: "In training time A2C was the cheapest in every environment, PPO cost 1.1–1.9× as much and SAC 6–9× as much, and the extra cost did not buy better results within this grid. Compared with the DDQN of Assignment 3, the best policy-gradient agent matched it on CartPole and Acrobot despite a shorter horizon (γ 0.9 instead of 0.99) and fell behind it on MountainCar, whose sparse reward neither approach handles reliably." },

    { h1: "References" },
    { numbered: [
      "V. Mnih et al., \"Asynchronous Methods for Deep Reinforcement Learning,\" ICML, 2016.",
      "J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, \"Proximal Policy Optimization Algorithms,\" arXiv:1707.06347, 2017.",
      "T. Haarnoja, A. Zhou, P. Abbeel and S. Levine, \"Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor,\" ICML, 2018.",
      "P. Christodoulou, \"Soft Actor-Critic for Discrete Action Settings,\" arXiv:1910.07207, 2019.",
      "J. Schulman, P. Moritz, S. Levine, M. Jordan and P. Abbeel, \"High-Dimensional Continuous Control Using Generalized Advantage Estimation,\" ICLR, 2016.",
      "M. Towers et al., \"Gymnasium: A Standard Interface for Reinforcement Learning Environments,\" arXiv:2407.17032, 2024.",
      "L. Biewald, \"Experiment Tracking with Weights and Biases,\" 2020. Software available from wandb.com.",
    ], ref: "numbers2" },
  ],
};
