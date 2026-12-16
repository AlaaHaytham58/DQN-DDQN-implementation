"""Create the Assignment 4 W&B report (charts for the 81 grid runs and the 9 best models).

Run once after run_grid.py and `evaluate_best.py --all --wandb`; every run creates a new report.
  py make_wandb_report.py
"""
import os

os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
import wandb_workspaces.reports.v2 as wr  # noqa: E402

from config import WANDB_ENTITY, WANDB_PROJECT  # noqa: E402

ENVS = {"CartPole-v1": "higher is better", "Acrobot-v1": "lower is better", "MountainCar-v0": "lower is better"}
ALGOS = ("ppo", "sac", "a2c")


def runset(name, filters):
    return wr.Runset(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=name, filters=filters)


def grid_filter(env, algo=None):
    f = f"Config('phase') == 'grid' and Config('env') == '{env}'"
    return f + (f" and Config('algo') == '{algo}'" if algo else "")


def env_section(env, better):
    by_algo = dict(groupby=wr.Config("algo"), groupby_aggfunc="mean", groupby_rangefunc="minmax")
    blocks = [
        wr.H2(env),
        wr.P(f"All 27 grid runs for {env} (3 algorithms x 3 gammas x 3 learning rates). Lines are the mean per "
             f"algorithm over its 9 cells; the band is the min-max range."),
        wr.PanelGrid(runsets=[runset(f"{env} grid", grid_filter(env))], panels=[
            wr.LinePlot(title=f"{env}: training reward", x="train/total_steps", y=["train/reward"],
                        smoothing_factor=0.9, **by_algo),
            wr.LinePlot(title=f"{env}: training episode duration", x="train/total_steps", y=["train/duration"],
                        smoothing_factor=0.9, **by_algo),
            wr.BarPlot(title=f"{env}: training time (s), mean and min-max over 9 cells", metrics=["train_time_sec"],
                       **by_algo),
            wr.ParallelCoordinatesPlot(title=f"{env}: gamma, learning rate and test reward", columns=[
                wr.ParallelCoordinatesPlotColumn(metric=wr.Config("gamma")),
                wr.ParallelCoordinatesPlotColumn(metric=wr.Config("lr"), log=True),
                wr.ParallelCoordinatesPlotColumn(metric=wr.SummaryMetric("test_mean_reward")),
                wr.ParallelCoordinatesPlotColumn(metric=wr.SummaryMetric("test_success_rate"))]),
        ]),
        wr.P(f"Every grid cell per algorithm (one line per gamma/learning-rate combination):"),
        wr.PanelGrid(runsets=[runset(a.upper(), grid_filter(env, a)) for a in ALGOS], panels=[
            wr.LinePlot(title=f"{env}: training reward per cell", x="train/total_steps", y=["train/reward"],
                        smoothing_factor=0.9, legend_fields=["algo", "gamma", "lr"]),
            wr.ScatterPlot(title=f"{env}: test mean reward vs learning rate", x=wr.Config("lr"),
                           y=wr.SummaryMetric("test_mean_reward"), log_x=True),
        ]),
        wr.P(f"Best model per algorithm, re-evaluated on the 100 final test episodes ({better}), and its video:"),
        wr.PanelGrid(runsets=[runset(f"{env} best", f"Config('phase') == 'best' and Config('env') == '{env}'")],
                     panels=[wr.LinePlot(title=f"{env}: test episode duration of the best models", x="test/episode",
                                         y=["test/duration"], legend_fields=["algo", "gamma", "lr"]),
                             wr.MediaBrowser(title=f"{env}: best-model videos", media_keys=["video"], num_columns=3)]),
    ]
    return blocks


def main():
    report = wr.Report(
        entity=WANDB_ENTITY, project=WANDB_PROJECT,
        title="CMPS458 Assignment 4: A2C, PPO and SAC",
        description="Hyperparameter grid (gamma x learning rate) for A2C, PPO and discrete SAC on CartPole-v1, "
                    "Acrobot-v1 and MountainCar-v0, with the best model per environment and algorithm.")
    blocks = [wr.P("Each run trains for a fixed number of environment steps (CartPole 200k, Acrobot 300k, "
                   "MountainCar 500k), then is tested for 100 deterministic episodes on seeds 10000-10099. "
                   "Group 'grid' holds the 81 training runs; group 'best' holds the re-evaluated best model per "
                   "environment and algorithm with its video.")]
    for env, better in ENVS.items():
        blocks += env_section(env, better)
    report.blocks = blocks
    report.save()
    print(report.url)


if __name__ == "__main__":
    main()
