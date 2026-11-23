"""The cap-to-organizer task's compartment test and layouts agree with the twin's own
(model.organizer_cell, layouts.organizer_gap); agent_101's sim/real2sim must be present."""

import numpy as np
import torch

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_mdp as c2m
from mjlab.tasks.manipulation.config.so101 import cap_to_organizer_mdp as c2o


def test_cell_of_matches_organizer_cell() -> None:
  t = twin.twin()
  o = t.model.ORGANIZER
  rng = np.random.default_rng(0)
  pts = rng.uniform(
    [-o["length"] / 2, -o["depth"] / 2, -0.005],
    [o["length"] / 2, o["depth"] / 2, o["height"] + 0.005],
    (20000, 3),
  )
  got = c2o.cell_of(torch.tensor(pts, dtype=torch.float64)).numpy()
  for p, g in zip(pts, got, strict=True):
    want = t.model.organizer_cell(p)
    assert (tuple(g) == (-1, -1)) if want is None else (tuple(g) == want), (p, g, want)
  # every cell is hit, and each centre maps to its own cell
  rc = torch.cartesian_prod(torch.arange(3), torch.arange(4))
  ctr = c2o.cell_centre_local(rc[:, 0], rc[:, 1])
  loc = torch.cat([ctr, torch.full((12, 1), 0.01)], dim=-1)
  assert torch.equal(c2o.cell_of(loc), rc)


def test_layouts_satisfy_the_twin_constraints() -> None:
  t = twin.twin()
  lay = t.layouts
  org, yaw, cap = c2o.sample_layouts(2000, "cpu")
  tip = c2m.constants()["rest_tip_xy"]
  cap_r = c2m.constants()["cap_d"] / 2
  for g, w, c in zip(org.numpy(), np.degrees(yaw.numpy()), cap.numpy(), strict=True):
    d = {"xy": list(g), "yaw_deg": float(w)}
    want = lay.organizer_gap(c, d)
    got = c2o.organizer_gap(
      torch.tensor(c), torch.tensor(g), torch.tensor(np.radians(w))
    )
    assert abs(float(got) - float(want)) < 1e-5
    assert want >= cap_r + lay.ORG_CAP_CLEARANCE - 1e-6
    assert lay.organizer_gap(tip, d, lid=False) >= lay.ORG_REST_CLEARANCE - 1e-6
    assert np.linalg.norm(c - tip) >= lay.REST_CLEARANCE - 1e-6
    assert abs(w - lay.ORG_POSE[2]) <= lay.ORG_DYAW + 1e-4
