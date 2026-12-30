"""The cap-to-mug task's mug is the twin's red party cup, and its success test agrees with
the twin's (metrics.cap_in_mug); agent_101's sim/real2sim must be present."""

import importlib
from types import SimpleNamespace

import numpy as np
import torch

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_mdp as c2m


def test_success_matches_the_twin(monkeypatch) -> None:
  d, cap = twin.mug_dims(), twin.scene().cap_dims()
  assert "cup" in d and not c2m.constants()["mug_handle"]
  metrics = importlib.import_module("real2sim.metrics")
  rng = np.random.default_rng(0)
  # cap centres all around the wall, over its whole height and a little past both ends
  a, r = rng.uniform(0, 2 * np.pi, 20000), rng.uniform(0.015, 0.036, 20000)
  z = rng.uniform(-0.005, d["height"] + 0.005, 20000)
  p = np.stack([r * np.cos(a), r * np.sin(a), z], -1)
  up = np.array([1.0, 0, 0, 0])
  origin = p - [0, 0, cap["height"] / 2]  # cap upright: its centre is half its height up
  want = metrics.cap_in_mug(origin, up, np.zeros(3), up, cap, d)
  local = torch.tensor(p, dtype=torch.float64)
  monkeypatch.setattr(c2m, "cap_in_mug_local", lambda env: local)
  got = c2m.cap_in_mug(SimpleNamespace()).numpy()
  assert np.array_equal(got, want) and 0.2 < want.mean() < 0.8
