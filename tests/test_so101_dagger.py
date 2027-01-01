"""The camera student's own rules in scripts/so101_twin/dagger.py: an episode ends a while
after the cap was let go in the cup, and only if it is still there; a broken simulation's
numbers reach no network; every part of a random look changes the pictures, which are as late
as drawn; and a robot gets the student that was trained."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/so101_twin"))
dagger = pytest.importorskip("dagger")
looks = pytest.importorskip("looks")


def test_an_episode_ends_a_while_after_the_arm_is_home(monkeypatch):
  env = SimpleNamespace(num_envs=3, device="cpu")
  # env 0 is done at decision 2; env 1 too, but the cap comes out at 4; env 2 never is
  now = {"finished": [False] * 3, "cap_in_mug": [False] * 3}
  for k in now:
    monkeypatch.setattr(dagger.m, k, lambda env, k=k: torch.tensor(now[k]))
  term = dagger.Finished(None, env)
  ends = []
  for t in range(8):
    now["finished"] = [t == 2, t == 2, False]
    now["cap_in_mug"] = [t >= 2, 2 <= t < 4, False]
    ends.append(term(env, hold=3).tolist())
  assert [e[0] for e in ends] == [False] * 5 + [True] * 3
  assert not any(e[1] or e[2] for e in ends)
  term.reset(torch.tensor([0]))
  assert term.since.tolist() == [0, 6, 0]


def test_broken_numbers_reach_no_network():
  good = torch.tensor([[-4.5, 0.0, 9.9]])
  bad = torch.tensor([[float("nan"), float("inf"), 1e30]])
  obs = TensorDict({"actor": torch.cat([good, bad])}, batch_size=2)
  assert dagger.sane(obs)["actor"].tolist() == [good[0].tolist(), [0.0, 100.0, 100.0]]


def test_pictures_are_as_late_as_drawn(monkeypatch):
  now = torch.tensor([[1.0], [1.0]])
  monkeypatch.setattr(dagger, "local_qpos", lambda env: now)
  p = object.__new__(dagger.Pictures)
  p.env, p.vary, p.pipes = SimpleNamespace(device="cpu"), False, []
  p.qpos, p.last = torch.zeros(2, 2, 1), torch.zeros(2, 1)
  p.late = torch.tensor([[[0.75], [0.75]], [[0.0], [0.5]]])  # front, grip
  p.start(torch.tensor([False, True]))  # env 1 just started: nothing older to see
  assert p.qpos[..., 0].tolist() == [[0.25, 1.0], [1.0, 1.0]]
  now = torch.tensor([[2.0], [3.0]])
  p.start(torch.tensor([False, False]))
  assert p.qpos[..., 0].tolist() == [[1.25, 1.5], [2.0, 2.0]]


def test_every_part_of_a_look_changes_the_pictures():
  """The table's brightness once changed nothing: its geom's colour hid the material's."""
  cfg = dagger.student_env_cfg(1, play=True)
  r = dagger.LooksRenderer(cfg, 21, {"front": (224, 168), "grip": (160, 120)}, 1)
  qpos = r.model.qpos0.copy()
  qpos[[7, 14]], qpos[[8, 15]] = [0.2, 0.1], -0.2  # the cup and the cap, in view

  def shot(look):
    r.look(look)
    out = {c: np.empty((h, w, 3), np.uint8) for c, (w, h) in r.sizes.items()}
    r.frame(qpos, out)
    return out["front"].astype(int)

  one = r.draw(np.random.default_rng(1))
  one.update(
    table=None, cables=[], lamp=None, table_gloss=[0.0, 0.0], cup_rgb=[0.6, 0.1, 0.1]
  )
  loop = {"link": 1, "points": looks._loop(np.random.default_rng(3))}
  other = {
    "table": 3,
    "table_rgb": 0.5 * one["table_rgb"],
    "table_gloss": [1.0, 0.0],
    "arm_rgb": [0.1, 0.8, 0.1],
    "servo_rgb": [0.5] * 3,
    "box_rgb": [0.9] * 3,
    "holder_rgb": [0.05] * 3,
    "lamp": {"at": [0.0, 0.0, 0.02], "radius": 0.004, "rgb": [1.0] * 3},
    "cap_rgb": [1.0, 0.0, 0.0],
    "cup_rgb": [0.1, 0.1, 0.9],
    "liner_rgb": [0.1] * 3,
    "cables": [{**loop, "radius": 0.003, "rgb": [1.0, 0.0, 1.0]}],
    "light_gain": 0.3,
    "ambient_gain": 0.3,
    "front_cam_mm": [30.0, 0.0, 0.0],
  }
  base = shot(one)
  for k, v in other.items():
    assert (np.abs(shot({**one, k: v}) - base).max(-1) > 3).sum() > 5, k
  assert (shot(one) == base).all()  # no look leaves anything behind


def test_it_remembers_the_last_decisions_only():
  past = torch.zeros(2, 3, 1)
  for t in range(1, 6):
    past = dagger.remember(past, torch.tensor([[float(t)], [-float(t)]]))
  assert past[..., 0].tolist() == [[3, 4, 5], [-3, -4, -5]]
  assert dagger.remember(torch.zeros(2, 0, 1), torch.ones(2, 1)).shape == (2, 0, 1)


@pytest.mark.parametrize("past", [0, 3])
def test_a_robot_gets_the_same_student(tmp_path, past: int):
  student = dagger.Student(past).eval()
  state = {"model": student.state_dict(), "past": past}
  torch.save(state, tmp_path / "student.pt")
  extra = {"contract.json": ""}
  ts = torch.jit.load(dagger.export(tmp_path / "student.pt"), _extra_files=extra)
  c = json.loads(extra["contract.json"])
  images = [
    torch.randint(255, (1, h, w, 3), dtype=torch.uint8)
    for w, h in dagger.SIZES.values()
  ]
  from_rest, last = torch.randn(1, 6), torch.tensor([[0.5, -1.0, 9.0, -9.0, 0.0, 2.0]])
  seen = dagger.own_senses({"actor": torch.cat([from_rest, last], dim=-1)})
  before = torch.randn(1, *c["past"])
  with torch.no_grad():
    ours, now = student(*images, seen, before)
    blank, _ = student(*images, seen, torch.zeros_like(before))
    theirs, after = ts(*images, from_rest + torch.tensor(c["rest"]), last, before)
  torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-4)
  torch.testing.assert_close(after, dagger.remember(before, now), atol=1e-4, rtol=1e-4)
  assert torch.equal(ours, blank) == (past == 0)  # what it remembers counts
  assert (c["fps"], c["frames"], c["last_action"]) == (30, 3, True)
  assert [round(3 * s, 6) for s in c["scale"][:5]] == [0.05] * 5
