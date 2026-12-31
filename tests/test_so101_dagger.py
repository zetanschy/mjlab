"""The camera student's own rules in scripts/so101_twin/dagger.py: an episode ends a while
after the cap was let go in the cup, and only if it is still there; a broken simulation's
numbers reach no network; and a robot gets the student that was trained."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/so101_twin"))
dagger = pytest.importorskip("dagger")


def test_an_episode_ends_a_while_after_the_drop(monkeypatch):
  env = SimpleNamespace(num_envs=3, device="cpu")
  # env 0 drops the cap at decision 2; env 1 too, but it comes out at 4; env 2 never does
  now = {"solved": [False] * 3, "cap_in_mug": [False] * 3}
  for k in now:
    monkeypatch.setattr(dagger.m, k, lambda env, k=k: torch.tensor(now[k]))
  term = dagger.Dropped(None, env)
  ends = []
  for t in range(8):
    now["solved"] = [t == 2, t == 2, False]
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


def test_a_robot_gets_the_same_student(tmp_path):
  student = dagger.Student().eval()
  torch.save({"model": student.state_dict()}, tmp_path / "student.pt")
  extra = {"contract.json": ""}
  ts = torch.jit.load(dagger.export(tmp_path / "student.pt"), _extra_files=extra)
  c = json.loads(extra["contract.json"])
  images = [
    torch.randint(255, (1, h, w, 3), dtype=torch.uint8)
    for w, h in dagger.SIZES.values()
  ]
  from_rest, last = torch.randn(1, 6), torch.tensor([[0.5, -1.0, 9.0, -9.0, 0.0, 2.0]])
  seen = dagger.own_senses({"actor": torch.cat([from_rest, last], dim=-1)})
  with torch.no_grad():
    ours = student(*images, seen)
    theirs = ts(*images, from_rest + torch.tensor(c["rest"]), last)
  torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-4)
  assert (c["fps"], c["frames"], c["last_action"]) == (30, 3, True)
  assert [round(3 * s, 6) for s in c["scale"][:5]] == [0.05] * 5
