import json
import random
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import gymnasium as gym
import numpy as np
import torch

from evaluation import evaluate, record
from experiment import rollout_masks, run_experiment, seed_everything
from train import get_args


class Scripted:
    def __init__(self, name, length, flags):
        self.spec = SimpleNamespace(id=name)
        self.length, self.flags = length, flags
        self.seeds = []

    def reset(self, seed):
        self.seeds.append(seed)
        self.i = 0
        return np.zeros(4), {}

    def step(self, action):
        self.i += 1
        flags = self.flags if self.i == self.length else (False, False)
        return np.array([self.i, 0, -self.i, 0]), 2, *flags, {}


def mock_act(obs, deterministic):
    assert deterministic and not torch.is_grad_enabled()
    return int(obs[0] > 0)


class SharedTests(unittest.TestCase):
    def test_legacy(self):
        self.assertEqual(get_args([])["algo"], "dqn")
        for env, episodes, lr, decay, memory in [
            ("CartPole-v1", 500, 3e-4, 2500, 10000),
            ("Acrobot-v1", 300, 1e-3, 5000, 50000),
            ("MountainCar-v0", 700, 1e-3, 20000, 50000),
        ]:
            cfg = get_args(["--env", env, "--algo", "ddqn"])
            keys = "episodes lr eps_decay memory_size gamma batch_size hidden tau test_episodes".split()
            self.assertEqual([cfg[k] for k in keys], [episodes, lr, decay, memory, .99, 128, 128, .005, 100])
        cfg = get_args("--algo dqn --lr 0.02 --gamma .8 --no_video --threads 1".split())
        self.assertEqual((cfg["lr"], cfg["gamma"], cfg["no_video"], cfg["threads"]), (.02, .8, True, 1))

    def test_environments(self):
        for name, dims in [("CartPole-v1", (4, 2)), ("Acrobot-v1", (6, 3)), ("MountainCar-v0", (2, 3))]:
            with closing(gym.make(name)) as env:
                self.assertEqual((env.observation_space.shape[0], env.action_space.n), dims)
                rows, _, traces = evaluate(env, mock_act, 2, True)
                self.assertEqual(len(rows), 2)
                for row, trace in zip(rows, traces):
                    self.assertEqual(len(trace["states"]), row["test/duration"] + 1)
                    self.assertEqual(len(trace["actions"]), row["test/duration"])
                    self.assertTrue(row["test/terminated"] or row["test/truncated"])

    def test_statistics(self):
        env = Scripted("CartPole-v1", 3, (True, False))
        rows, summary, traces = evaluate(env, mock_act, diagnostics=True)
        self.assertEqual(env.seeds, list(range(10000, 10100)))
        self.assertEqual(traces[0]["actions"], [0, 1, 1])
        self.assertEqual(rows[0]["test/action_switch_frequency"], .5)
        self.assertEqual(rows[0]["test/mean_abs_pole_angle"], 1.5)
        self.assertEqual(rows[0]["test/cart_displacement_range"], 3)
        self.assertEqual(summary["test_success_rate"], 0)
        for metric, value in [("duration", 3), ("reward", 6)]:
            for stat in ["mean", "min", "max", "std"]:
                self.assertEqual(summary[f"test_{stat}_{metric}"], 0 if stat == "std" else value)

    def test_boundaries(self):
        for name in ["Acrobot-v1", "MountainCar-v0"]:
            for flags in [(True, False), (False, True), (True, True)]:
                rows, summary, _ = evaluate(Scripted(name, 1, flags), mock_act, 1)
                self.assertEqual((rows[0]["test/terminated"], rows[0]["test/truncated"]), flags)
                self.assertEqual(summary["test_success_rate"], float(flags[0]))
                self.assertEqual(rollout_masks(*flags), (float(not flags[0]), 0))
        self.assertEqual(rollout_masks(False, False), (1, 1))
        env = Scripted("CartPole-v1", 500, (False, True))
        self.assertEqual(evaluate(env, mock_act, 1)[1]["test_success_rate"], 1)

    def test_seeding(self):
        with closing(gym.make("CartPole-v1")) as env:
            def sample():
                obs = seed_everything(27, env)
                return (obs.tolist(), random.random(), np.random.rand(), torch.rand(2).tolist(),
                        [env.action_space.sample() for _ in range(10)])
            self.assertEqual(sample(), sample())

    @patch("experiment.wandb.init")
    def test_isolation_and_budget(self, init):
        def trainer(t, device, folder):
            while not t.finished:
                t.step(0)
            t.log_update(actor_loss=.2)
            return mock_act

        with tempfile.TemporaryDirectory() as root:
            cfg = get_args(["--algo", "ppo", "--output_dir", root, "--total_steps", "2",
                            "--test_episodes", "1", "--no_video", "--name", "../baseline"])
            a, b = [run_experiment(cfg, trainer) for _ in range(2)]
            self.assertNotEqual(a, b)
            self.assertEqual(a.parent, Path(root))
            for folder in (a, b):
                data = json.loads((folder / "results.json").read_text())
                self.assertEqual(data["summary"]["total_env_steps"], 2)
                self.assertEqual(data["train"], [])
                self.assertEqual(data["updates"], [{"train/actor_loss": .2, "train/total_steps": 2}])
                self.assertEqual(len(data["test"]), 1)
        init.assert_not_called()

    @patch("experiment.wandb.init")
    def test_pending(self, init):
        cfg = get_args(["--algo", "sac", "--wandb_mode", "online"])
        self.assertNotIn("eps_decay", cfg)
        # Every listed algorithm is implemented; an unknown one must still fail before W&B starts.
        cfg["algo"] = "unknown"
        with self.assertRaisesRegex(SystemExit, "not implemented"):
            run_experiment(cfg)
        init.assert_not_called()

    @patch("experiment.wandb.init")
    def test_cleanup(self, init):
        with tempfile.TemporaryDirectory() as root, closing(gym.make("CartPole-v1")) as env:
            cfg = get_args(["--algo", "sac", "--wandb_mode", "offline", "--output_dir", root])
            with patch("experiment.gym.make", return_value=env), patch.object(env, "close") as close:
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    run_experiment(cfg, MagicMock(side_effect=RuntimeError("interrupted")))
                close.assert_called_once()
                init.return_value.__exit__.assert_called_once()

    def test_recording(self):
        with tempfile.TemporaryDirectory() as root:
            video = record("CartPole-v1", mock_act, root)
            self.assertGreater(video.stat().st_size, 0)
