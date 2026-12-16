import json
import math
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import torch

from actor_critic import ActorCritic
from buffers import RolloutBuffer, collect_rollout
from evaluation import evaluate
from experiment import Training, run_experiment
from ppo_agent import clipped_loss, load_ppo, train_ppo, update_ppo
from train import get_args


def config(*args):
    return get_args(["--algo", "ppo", "--device", "cpu", "--no_video",
                     "--eval_seed", "20000", "--epochs", "3", "--minibatch_size", "4", *args])


class PPOTests(unittest.TestCase):
    def test_defaults(self):
        p = get_args(["--algo", "ppo"])
        a = get_args(["--algo", "a2c"])
        self.assertEqual((p["epochs"], p["minibatch_size"], p["clip_epsilon"]), (10, 64, .2))
        self.assertEqual((p["lr"], p["rollout_length"], p["normalize_advantages"]), (.0003, 1024, True))
        self.assertEqual((a["lr"], a["rollout_length"], a["normalize_advantages"]), (.001, 32, False))
        self.assertFalse(config("--no_normalize_advantages")["normalize_advantages"])

    def test_identical_policy(self):
        model = ActorCritic(4, 2)
        obs = torch.randn(9, 4)
        policy, _ = model(obs)
        actions = policy.sample()
        new, _, _ = model.evaluate_actions(obs, actions)
        loss, ratio, _ = clipped_loss(new, policy.log_prob(actions).detach(), torch.ones(9), .2)
        torch.testing.assert_close(ratio, torch.ones(9))
        self.assertAlmostEqual(loss.item(), -1.)

    def test_signed_clipping(self):
        # Ratios 1.5 and .5. Positive advantages cap improvement at 1.2,
        # negative ones floor it at .8. Worsening changes stay unclipped.
        old = torch.tensor([.4, .4]).log()
        for sign, expected in [(1, -(2.4 + 1.) / 2), (-1, (3. + 1.6) / 2)]:
            new = torch.tensor([.6, .2]).log().requires_grad_()
            loss, _, _ = clipped_loss(new, old, torch.full((2,), sign * 2.), .2)
            self.assertAlmostEqual(loss.item(), expected, places=5)
            loss.backward()
            self.assertEqual(new.grad[0 if sign == 1 else 1].item(), 0.)

    def test_epochs_and_frozen_targets(self):
        cfg = config("--total_steps", "11")
        with closing(gym.make("CartPole-v1", max_episode_steps=3)) as env:
            t = Training(env, cfg, None)
            model = ActorCritic(4, 2, 16)
            buf = RolloutBuffer()
            collect_rollout(t, model, buf, "cpu")
        old = torch.stack([s.log_prob for s in buf.steps]).clone()
        adv, targets = buf.gae(.9, .95, True)
        self.assertFalse(adv.requires_grad or targets.requires_grad)
        before = {k: p.clone() for k, p in model.named_parameters()}
        orders = []
        randperm = torch.randperm

        def shuffle(*args, **kwargs):
            orders.append(randperm(*args, **kwargs))
            return orders[-1]

        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        with patch("ppo_agent.torch.randperm", side_effect=shuffle), \
             patch("ppo_agent.clipped_loss", wraps=clipped_loss) as losses, \
             patch.object(buf, "gae", wraps=buf.gae) as gae:
            stats = update_ppo(model, optimizer, buf, cfg)
        gae.assert_called_once_with(.9, .95, True)
        self.assertEqual((len(orders), stats["epochs"], stats["minibatch_updates"]), (3, 3, 9))
        self.assertFalse(torch.equal(orders[0], orders[1]))
        for epoch, order in enumerate(orders):
            self.assertEqual(sorted(order.tolist()), list(range(11)))
            for j, ids in enumerate(order.split(4)):
                _, ref, advantages, _ = losses.call_args_list[epoch * 3 + j].args
                self.assertFalse(ref.requires_grad or advantages.requires_grad)
                torch.testing.assert_close(ref, old[ids])
                torch.testing.assert_close(advantages, adv[ids])
        torch.testing.assert_close(old, torch.stack([s.log_prob for s in buf.steps]))
        self.assertTrue(all(math.isfinite(x) for x in stats.values()))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        for net in ("actor", "critic"):
            self.assertTrue(any(not torch.equal(before[k], p) for k, p in model.named_parameters()
                                if k.startswith(net)))

    def test_single_transition_and_reload(self):
        with tempfile.TemporaryDirectory() as root, closing(gym.make("CartPole-v1")) as env:
            t = Training(env, config("--total_steps", "1", "--hidden", "16"), None)
            act = train_ppo(t, "cpu", Path(root))
            self.assertEqual(t.updates[0]["train/minibatch_updates"], 3)
            self.assertTrue(all(math.isfinite(x) for x in t.updates[0].values()))
            loaded = load_ppo(Path(root) / "ppo.pt")
            for obs in torch.randn(64, 4):
                self.assertEqual(act(obs), loaded(obs))
            self.assertEqual(evaluate(env, act, 3, seed_start=20000),
                             evaluate(env, loaded, 3, seed_start=20000))

    def test_runner_partial_rollout(self):
        with tempfile.TemporaryDirectory() as root:
            folder = run_experiment(config("--total_steps", "13", "--rollout_length", "10",
                                           "--test_episodes", "2", "--output_dir", root))
            data = json.loads((folder / "results.json").read_text())
            self.assertEqual([(u["train/total_steps"], u["train/minibatch_updates"])
                              for u in data["updates"]], [(10, 9), (13, 3)])
            self.assertEqual(len(data["test"]), 2)
            self.assertTrue((folder / "ppo.pt").exists())
