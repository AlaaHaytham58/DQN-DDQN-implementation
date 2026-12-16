import json
import math
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from experiment import Training, run_experiment
from sac_agent import SAC, ReplayBuffer, SACActor, TwinQ, load_sac, soft_targets, soft_update, train_sac
from train import get_args


def config(*args):
    return get_args(["--algo", "sac", "--device", "cpu", "--no_video", "--eval_seed", "20000", *args])


class SACTests(unittest.TestCase):
    def test_defaults(self):
        cfg = get_args(["--algo", "sac"])
        keys = "buffer_size batch_size tau learning_starts target_entropy_ratio init_alpha max_alpha log_every lr".split()
        self.assertEqual([cfg[k] for k in keys], [100_000, 128, .005, 1000, .7, 1., 10., 1000, 3e-4])
        for bad in (["--tau", "0"], ["--batch_size", "10", "--buffer_size", "5"], ["--target_entropy_ratio", "2"],
                    ["--init_alpha", "20"]):
            with self.assertRaises(SystemExit):
                config(*bad)

    def test_shapes(self):
        for n, k in [(4, 2), (6, 3), (2, 3)]:
            actor, critic = SACActor(n, k), TwinQ(n, k)
            x = torch.randn(8, n)
            probs, log_probs = actor(x)
            torch.testing.assert_close(probs.sum(-1), torch.ones(8))
            torch.testing.assert_close(log_probs.exp(), probs)
            self.assertEqual([q.shape for q in critic(x)], [(8, k), (8, k)])
            self.assertEqual(actor.act(x[0]), actor.net(x[0]).argmax().item())
            self.assertIn(actor.act(x[0].numpy(), deterministic=False), range(k))

    def test_soft_targets(self):
        # Fixed policy probabilities [.25, .75] and target critics with min Q = [1, 3].
        actor = SACActor(1, 2, 4)
        critic = TwinQ(1, 2, 4)
        with torch.no_grad():
            for net in (actor.net, critic.q1, critic.q2):
                for layer in net:
                    if isinstance(layer, torch.nn.Linear):
                        layer.weight.zero_()
                        layer.bias.zero_()
            actor.net[-1].bias.copy_(torch.tensor([0., math.log(3.)]))
            critic.q1[-1].bias.copy_(torch.tensor([1., 5.]))
            critic.q2[-1].bias.copy_(torch.tensor([2., 3.]))
        probs = torch.tensor([.25, .75])
        alpha = .5
        soft_value = (probs * (torch.tensor([1., 3.]) - alpha * probs.log())).sum()
        rewards = torch.tensor([1., 1.])
        terminated = torch.tensor([1., 0.])  # the second row is a time limit: it bootstraps
        y = soft_targets(actor, critic, rewards, torch.zeros(2, 1), terminated, .9, alpha)
        torch.testing.assert_close(y, torch.stack([torch.tensor(1.), 1 + .9 * soft_value]))

    def test_soft_update(self):
        a, b = TwinQ(4, 2), TwinQ(4, 2)
        before = [p.clone() for p in a.parameters()]
        soft_update(a, b, 1.)
        self.assertTrue(all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters())))
        c = TwinQ(4, 2)
        soft_update(a, c, .5)
        for p, q, r in zip(a.parameters(), b.parameters(), c.parameters()):
            torch.testing.assert_close(p, (q + r) / 2)
        self.assertFalse(all(torch.equal(p, q) for p, q in zip(a.parameters(), before)))

    def test_replay(self):
        buf = ReplayBuffer(3, 2)
        for i in range(5):
            buf.add(np.full(2, i), i % 2, float(i), np.full(2, i + 1), i == 4)
        self.assertEqual((len(buf), buf.pos), (3, 2))
        self.assertEqual(sorted(buf.rewards.tolist()), [2., 3., 4.])
        obs, actions, rewards, next_obs, terminated = buf.sample(16, "cpu")
        self.assertEqual((obs.dtype, actions.dtype, obs.shape), (torch.float32, torch.int64, (16, 2)))
        torch.testing.assert_close(next_obs, obs + 1)
        torch.testing.assert_close(terminated, (rewards == 4).float())

    def test_update(self):
        cfg = config("--hidden", "16", "--lr", "0.01")
        agent = SAC(4, 2, cfg, "cpu")
        buf = ReplayBuffer(64, 4)
        for _ in range(64):
            buf.add(np.random.randn(4), np.random.randint(2), 1., np.random.randn(4), False)
        frozen = [p.clone() for p in agent.target.parameters()]
        nets = {name: [p.clone() for p in net.parameters()] for name, net in
                (("actor", agent.actor), ("q1", agent.critic.q1), ("q2", agent.critic.q2))}
        metrics = agent.update(buf.sample(32, "cpu"))
        self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
        for name, net in (("actor", agent.actor), ("q1", agent.critic.q1), ("q2", agent.critic.q2)):
            self.assertTrue(any(not torch.equal(p, q) for p, q in zip(net.parameters(), nets[name])), name)
        # Targets move only by Polyak averaging: tau of the way toward the updated critic.
        for t, f, c in zip(agent.target.parameters(), frozen, agent.critic.parameters()):
            torch.testing.assert_close(t, f + cfg["tau"] * (c - f))

    def test_alpha_direction(self):
        for ratio, falls in [(.1, True), (1., False)]:
            agent = SAC(4, 2, config("--hidden", "16", "--target_entropy_ratio", str(ratio)), "cpu")
            buf = ReplayBuffer(32, 4)
            for _ in range(32):
                buf.add(np.random.randn(4), 0, 0., np.random.randn(4), True)
            agent.update(buf.sample(32, "cpu"))
            # A fresh policy's entropy is between .1 and 1 times log 2.
            self.assertEqual(agent.log_alpha.item() < 0, falls)

    def test_alpha_cap(self):
        # A deterministic policy has zero entropy, below any positive target, so alpha keeps rising.
        agent = SAC(4, 2, config("--hidden", "16", "--target_entropy_ratio", "1", "--lr", ".5",
                                 "--init_alpha", "1", "--max_alpha", "2"), "cpu")
        buf = ReplayBuffer(32, 4)
        for _ in range(32):
            buf.add(np.random.randn(4), 0, 0., np.random.randn(4), True)
        for _ in range(20):
            agent.update(buf.sample(32, "cpu"))
        self.assertAlmostEqual(agent.log_alpha.exp().item(), 2., places=5)

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as root, closing(gym.make("Acrobot-v1")) as env:
            cfg = config("--env", "Acrobot-v1", "--hidden", "16", "--total_steps", "40",
                         "--learning_starts", "10", "--batch_size", "8", "--log_every", "16")
            t = Training(env, cfg, None)
            act = train_sac(t, "cpu", Path(root))
            self.assertEqual([u["train/total_steps"] for u in t.updates], [16, 32, 40])
            self.assertEqual([u["train/updates"] for u in t.updates], [7, 16, 8])
            restored = load_sac(Path(root) / "sac.pt")
            for obs in torch.randn(64, 6):
                self.assertEqual(act(obs), restored(obs))

    def test_runner(self):
        with tempfile.TemporaryDirectory() as root:
            folder = run_experiment(config("--output_dir", root, "--total_steps", "60",
                                           "--learning_starts", "20", "--batch_size", "8",
                                           "--test_episodes", "2"))
            data = json.loads((folder / "results.json").read_text())
            self.assertEqual(data["summary"]["total_env_steps"], 60)
            self.assertEqual(len(data["test"]), 2)
            self.assertTrue((folder / "sac.pt").exists())
