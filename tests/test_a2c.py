import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import torch

from a2c_agent import load_a2c, train_a2c, update_a2c
from actor_critic import ActorCritic
from buffers import RolloutBuffer, Transition, collect_rollout
from experiment import Training, run_experiment
from train import get_args


def config(*args):
    return get_args(["--algo", "a2c", "--device", "cpu", "--no_video", *args])


class A2CTests(unittest.TestCase):
    def test_policy(self):
        for n, k in [(4, 2), (6, 3), (2, 3)]:
            model = ActorCritic(n, k)
            x = torch.randn(8, n)
            for obs in (x, x[0]):
                policy, values = model(obs)
                self.assertEqual(values.shape, obs.shape[:-1])
                self.assertEqual(policy.logits.shape, (*obs.shape[:-1], k))
                torch.testing.assert_close(policy.probs.sum(-1), torch.ones_like(values))
                a = policy.sample()
                self.assertTrue(((a >= 0) & (a < k)).all())
                lp, entropy, _ = model.evaluate_actions(obs, a)
                torch.testing.assert_close(lp, policy.log_prob(a))
                self.assertTrue((entropy >= 0).all())
            self.assertEqual(model.act(x[0]), model.actor(x[0]).argmax().item())
            self.assertIn(model.act(x[0], False), range(k))

    def test_gae_boundaries(self):
        buf = RolloutBuffer()
        # gamma=.5, lambda=.5. Residuals 1, 2, 3, 4. Only the first
        # transition may include the next residual. Last step is a rollout cut.
        for r, v, nv, term, trunc in [(1, 1, 2, False, False), (4, 2, 50, True, False),
                                     (2, 1, 4, False, True), (3, 2, 6, False, False)]:
            value = torch.tensor(float(v), requires_grad=True)
            buf.add(Transition(torch.zeros(4), torch.tensor(0), r, value,
                               torch.tensor(float(nv)), torch.tensor(-.5), term, trunc))
        adv, returns = buf.gae(.5, .5)
        torch.testing.assert_close(adv, torch.tensor([1.5, 2, 3, 4]))
        torch.testing.assert_close(returns, torch.tensor([2.5, 4, 4, 6]))
        self.assertFalse(adv.requires_grad or returns.requires_grad)
        normalized, targets = buf.gae(.5, .5, True)
        torch.testing.assert_close(targets, returns)
        self.assertAlmostEqual(normalized.mean().item(), 0, places=6)
        buf.clear()
        self.assertFalse(buf.steps)

    def test_timeout_before_reset(self):
        with closing(gym.make("CartPole-v1", max_episode_steps=1)) as env:
            t = Training(env, config("--episodes", "2"), None)
            model = ActorCritic(4, 2)
            buf = RolloutBuffer()
            collect_rollout(t, model, buf, "cpu")
            self.assertEqual(len(buf.steps), 2)
            first = buf.steps[0]
            self.assertTrue(first.truncated)
            env.reset(seed=0)
            final = env.step(first.action.item())[0]
            torch.testing.assert_close(first.next_value, model.critic(torch.tensor(final)).squeeze())
            self.assertFalse(first.log_prob.requires_grad)
            self.assertEqual(len(t.rows), 2)

    def test_single_step_update(self):
        with closing(gym.make("CartPole-v1")) as env:
            cfg = config("--total_steps", "1", "--normalize_advantages")
            t = Training(env, cfg, None)
            model = ActorCritic(4, 2)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
            buf = RolloutBuffer()
            collect_rollout(t, model, buf, "cpu")
            self.assertEqual(len(buf.steps), 1)
            before = {k: p.clone() for k, p in model.named_parameters()}
            metrics = update_a2c(model, optimizer, buf, cfg)
            self.assertTrue(torch.isfinite(torch.tensor(list(metrics.values()))).all())
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            for net in ("actor", "critic"):
                self.assertTrue(any(not torch.equal(before[k], p) for k, p in model.named_parameters()
                                    if k.startswith(net)))
            norm = torch.cat([p.grad.flatten() for p in model.parameters()]).norm()
            self.assertLessEqual(norm.item(), cfg["max_grad_norm"] + 1e-5)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as root, closing(gym.make("Acrobot-v1")) as env:
            t = Training(env, config("--env", "Acrobot-v1", "--hidden", "16", "--total_steps", "5"), None)
            act = train_a2c(t, "cpu", Path(root))
            restored = load_a2c(Path(root) / "a2c.pt")
            for obs in torch.randn(64, 6):
                self.assertEqual(act(obs), restored(obs))

    def test_runner(self):
        with tempfile.TemporaryDirectory() as root:
            folder = run_experiment(config("--output_dir", root, "--total_steps", "33",
                                           "--test_episodes", "2", "--diagnostics"))
            data = json.loads((folder / "results.json").read_text())
            self.assertEqual([u["train/total_steps"] for u in data["updates"]], [32, 33])
            self.assertEqual(len(data["test"]), 2)
            self.assertTrue((folder / "trajectories.json").exists())
            self.assertTrue((folder / "a2c.pt").exists())
