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
    { todo: { who: "Asmahan", items: [
      "The shared actor-critic networks (separate actor and critic MLPs, 2 × 128 Tanh), the rollout buffer and GAE [5].",
      "A2C and PPO: what each update does, and how an episode that ends at the time limit (truncation) is bootstrapped while a real termination is not.",
      "Table 2 below already lists every fixed setting of the three algorithms; keep it, or move it into your text.",
    ] } },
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
      ["Asmahan's laptop", "*Asmahan: CPU, RAM, operating system*"],
      ["Software", `Python ${F.versions.python}, PyTorch ${F.versions.torch} (CPU), Gymnasium ${F.versions.gymnasium}, W&B ${F.versions.wandb}`],
      ["Parallel runs", "Each run is a separate single-threaded process (OMP_NUM_THREADS = 1). On Alaa's laptop 4 to 10 runs (mostly 6) trained at the same time, so wall-clock training times include some competition for the CPU."],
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
      "**SAC target entropy:** with the usual target of 0.98·log|A| [4], the temperature α grew without bound on CartPole-v1 (above 10⁶) and the agent stayed random. A target of 0.7·log|A| gave the best CartPole result (test 334 after 50,000 steps); 0.5·log|A| was worse (125).",
      "**SAC implementation check:** at γ = 0.99, outside the assignment grid, SAC solved CartPole-v1 (500 ± 0 after 50,000 steps) and Acrobot-v1 (−83 ± 14, every test successful, after 60,000 steps). This confirms that the SAC failures at γ ≤ 0.9 reported below come from the discount factor, not from the implementation.",
      `**SAC temperature cap:** the first MountainCar SAC run at γ 0.9, lr 10⁻³ collapsed to a deterministic policy (entropy ${F.divergence.entropy}). Its entropy gradient then vanished, α kept rising to ${F.divergence.alpha}, and the critic targets overflowed to NaN after ${F.divergence.steps} steps. α was therefore capped at 10. No other SAC run ever had α above its starting value of 1, and 300 updates with and without the cap gave bit-identical weights, so the cap changes only that run, which was trained again. In the rerun α again rose to the cap as the policy became deterministic, but the run finished normally and, like every MountainCar SAC run, never reached the flag.`,
    ] },

    // ---------------------------------------------------------------- 3
    { h1: "3. Grid Search Results", newPage: true },
    { p: `Tables 6–8 list the test result of every grid cell and Figure 1 shows the same numbers as heatmaps. ${missing ? "Cells marked *pending* had not been trained yet when this draft was built." : ""}` },
    { figure: { path: "charts/a4/hyperparameter_heatmaps.png", caption: "Mean test reward of every γ × learning-rate cell. Each row of panels is one environment and shares one colour scale; darker is better; — marks a cell not yet trained.", width: 6.2 } },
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
    { h2: "4.1 CartPole-v1" }, { todo: { who: "Asmahan", text: "Training time and performance of PPO, SAC and A2C on CartPole-v1." } },
    { h2: "4.2 Acrobot-v1" }, { todo: { who: "Asmahan", text: "Training time and performance of PPO, SAC and A2C on Acrobot-v1." } },
    { h2: "4.3 MountainCar-v0" }, { todo: { who: "Asmahan", text: "Training time and performance of PPO, SAC and A2C on MountainCar-v0." } },
    { h2: "4.4 Answer to Question 1.1" },
    { todo: { who: "Asmahan", items: [
      "Available data: train_time_sec of every run in results/a4_runs.csv; figures charts/a4/train_time.png and charts/a4/train_reward_<env>.png.",
      "Compare training times only between runs from the same laptop, since the two laptops differ in speed. On Alaa's laptop 4–10 runs shared the CPU, and SAC (one gradient update per environment step) took about 3–10 times longer than PPO and A2C for the same number of steps.",
    ] } },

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
    { todo: { who: "Asmahan", items: [
      "Per environment: the best PPO, SAC and A2C against the best DDQN of Assignment 3 (CartPole 500 ± 0; Acrobot 81.2 ± 9.8 steps; MountainCar 117.0 ± 22.8 steps, batch 64, the only A3 run that solved it). Tables 9–10 and Figures 2–6 already include the DDQN reference.",
      "Best-model videos of A3 DDQN are in videos/assignment3-best/ and those of A4 in videos/assignment4/.",
      "Keep in mind that every A3 run used γ = 0.99, which the A4 grid does not include.",
    ] } },
    { h1: "8. Question 3: Best Hyperparameters Compared with Assignment 3" },
    { q: "Question 3: Do the hyperparameter tuning results match the best hyperparameters used in the previous assignment? Describe your interpretation." },
    { todo: { who: "Asmahan", items: [
      "Assignment 3: γ = 0.99 was best in every environment; the best learning rate was 3×10⁻⁴ on CartPole and 10⁻³ on Acrobot and MountainCar.",
      "Assignment 4: the best cells are in Table 9 and Figure 1. The A4 grid stops at γ = 0.9, so its best γ cannot match A3 by construction: discuss why the largest γ in the grid won, and compare the learning rates directly.",
    ] } },
    { h1: "9. Limitations" },
    { todo: { who: "Asmahan", items: [
      "One seed per cell, so differences of a few steps are within run-to-run noise.",
      "The final checkpoint is tested, so a late collapse in training lowers the result (A2C on Acrobot, PPO on CartPole).",
      "The γ grid stops at 0.9, below the horizon Acrobot and MountainCar need.",
      "Two laptops and up to 10 parallel runs, so training times are only roughly comparable.",
      "Fixed settings that were not tuned: the entropy bonus 0.01, SAC's target entropy 0.7·log|A| and its α cap.",
    ] } },

    // ---------------------------------------------------------------- 10
    { h1: "10. Conclusion", newPage: true },
    ...F.text.conclusion.map((p) => ({ p })),
    { table: { caption: "Summary of results across environments", widths: [1.8, 2, 2, 2], leftFirst: true,
      header: ["Aspect", "CartPole-v1", "Acrobot-v1", "MountainCar-v0"], rows: F.summaryRows } },
    { p: "Three lessons hold across the environments:" },
    { numbered: F.lessons },
    { todo: { who: "Asmahan", text: "Add one or two sentences on training time and the DDQN comparison once Sections 4 and 7 are written, and fill the two rows of Table 11 marked for you." } },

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
