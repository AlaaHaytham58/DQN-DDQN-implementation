"""Evaluation and recording for policies with act(observation, deterministic=True) -> int."""
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import gymnasium as gym
import numpy as np
import torch
from gymnasium.wrappers import RecordVideo


def _episode(env, act, seed, diagnostics):
    obs, _ = env.reset(seed=seed)
    states = [obs.tolist()] if diagnostics else []
    actions = []
    steps, total = 0, 0.0
    while True:
        action = int(act(obs, deterministic=True))
        obs, reward, terminated, truncated, _ = env.step(action)
        steps += 1
        total += float(reward)
        if diagnostics:
            states.append(obs.tolist())
            actions.append(action)
        if terminated or truncated:
            break

    cart = env.spec.id == "CartPole-v1"
    success = steps >= 500 if cart else bool(terminated)
    row = {"test/reward": total, "test/duration": steps, "test/success": success,
           "test/terminated": bool(terminated), "test/truncated": bool(truncated)}
    trajectory = None
    if diagnostics:
        trajectory = {"states": states, "actions": actions}
        if cart:
            trajectory["columns"] = ["cart_position", "cart_velocity", "pole_angle", "pole_angular_velocity"]
            values = np.asarray(states)
            switches = np.count_nonzero(np.diff(actions))
            row.update({
                "test/action_switch_frequency": float(switches / max(1, steps - 1)),
                "test/mean_abs_pole_angle": float(np.abs(values[:, 2]).mean()),
                "test/cart_displacement_range": float(np.ptp(values[:, 0])),
            })
    return row, trajectory


@torch.inference_mode()
def evaluate(env, act, episodes=100, diagnostics=False, seed_start=10_000):
    """Caller owns env. Supply an inference-only callback with models in eval mode."""
    if episodes < 1:
        raise ValueError("Evaluation requires at least one episode")
    rows, trajectories = [], []
    for i in range(episodes):
        row, trace = _episode(env, act, seed_start + i, diagnostics)
        rows.append({"test/episode": i, **row})
        if trace is not None:
            trajectories.append(trace)
    summary = {"test_success_rate": float(np.mean([r["test/success"] for r in rows]))}
    for metric in ("duration", "reward"):
        values = [r[f"test/{metric}"] for r in rows]
        for stat, fn in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
            summary[f"test_{stat}_{metric}"] = float(fn(values))
    return rows, summary, trajectories


@torch.inference_mode()
def record(env_id, act, output_dir):
    """Record a single episode independently of training or checkpoint format."""
    folder = Path(output_dir) / "videos" / uuid4().hex
    base = gym.make(env_id, render_mode="rgb_array")
    try:
        env = RecordVideo(base, video_folder=str(folder), episode_trigger=lambda i: True,
                          name_prefix=env_id)
    except BaseException:
        base.close()
        raise
    with closing(env):
        _episode(env, act, 123, False)
    return next(folder.glob("*.mp4"))
