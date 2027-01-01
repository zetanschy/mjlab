"""The cap-to-mug start states (cap_to_mug_resets): a saved state comes back whole, and what
the check let through is a start (agent_101's sim/real2sim and thirdparty/uwlab needed)."""

import pytest
import torch
from conftest import get_test_device

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_cfgs as cfgs
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_mdp as m
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_resets as resets

N = 64


@pytest.fixture(scope="module")
def env():
  torch.manual_seed(0)
  cfg = cfgs.so101_cap_to_mug_env_cfg(play=True, num_envs=N)
  cfg.rewards, cfg.terminations, cfg.curriculum = {}, {}, {}
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  env.reset()
  yield env
  env.close()


def test_the_cap_and_the_mug_rest_on_the_table_without_wobbling(env) -> None:
  """mujoco_warp gives a cylinder one contact on the table's box (twin's
  _plane_under_objects): both wobbled, and some caps on their edge sent the step to NaN."""
  env.reset()  # the arm at rest, clear of the task's layout
  for _ in range(30):
    env.step(torch.zeros(N, 6, device=env.device))
  for name in (m.CAP, m.MUG):
    spin = env.scene[name].data.root_link_ang_vel_w.norm(dim=-1)
    assert spin.median() < 0.01, name
  names = [env.sim.mj_model.geom(i).name for i in range(env.sim.mj_model.ngeom)]
  c, n = env.sim.data.contact, int(env.sim.data.nacon[0])
  pair = torch.tensor(
    [names.index("robot/table_top"), names.index("cap0/cap0_collision")]
  )
  on_table = (c.geom[:n].cpu().sort(dim=-1).values == pair.sort().values).all(dim=-1)
  assert on_table.sum() >= 3 * N


def test_a_state_comes_back_whole_and_a_reset_keeps_its_servo_targets(env) -> None:
  states, found = resets.propose_held(env)
  assert found.float().mean() > 0.8
  even = torch.arange(N, device=env.device) % 2 == 0
  half = (found & even).nonzero().flatten()  # a proposal not found is no state at all
  before = resets.read_states(env)
  resets.write_states(env, half, states[half])
  env.action_manager.reset(half)
  env.sim.forward()
  after = resets.read_states(env)
  assert torch.allclose(after[half], states[half], atol=1e-5)
  assert torch.equal(after[~even], before[~even])  # the other envs are untouched
  act = env.action_manager.get_term("joint_pos")
  assert torch.allclose(act._goal[half], resets.split(states)["target"][half])


@pytest.mark.parametrize("family", list(resets.PROPOSE))
def test_a_kept_state_stays_put_and_is_not_finished(env, family: str) -> None:
  kept, met = resets.settled(env, family)
  assert len(kept) >= 4, met
  again = kept[torch.arange(N, device=env.device) % len(kept)]
  still = resets.hold(env, again, 15)
  ok = torch.stack(list(resets.check(env, family, again, still).values())).all(dim=0)
  # goal: a dozen distinct states, and a finger that brushes the cup fails one (9% do)
  assert ok.float().mean() > (0.6 if family == "goal" else 0.9)
  if family == "home":
    assert m.solved(env).float().mean() > 0.9 and not m.finished(env).any()
    assert (m.arm_to_rest(env) < 1.0).float().mean() > 0.03  # some are nearly home
  else:
    assert not m.solved(env).any()
  touching = m.fingers_on_cap(env).all(-1).float().mean()
  if family in ("goal", "held"):
    assert touching > 0.9
  if family in ("near", "scripted"):
    assert (
      0 < touching < 0.9
    )  # some closed on the cap (1 in 5 of near), some still open


def test_letting_go_over_the_mug_solves_it(env) -> None:
  """What `goal` starts are for: from them, opening the jaw alone mostly succeeds."""
  kept, _ = resets.settled(env, "goal")
  start = kept[torch.arange(N, device=env.device) % len(kept)]
  resets.hold(env, start, 1)
  open_jaw = torch.zeros(N, 6, device=env.device)
  open_jaw[:, 5] = 0.5
  for i in range(30):
    env.step(open_jaw if i < 12 else torch.zeros_like(open_jaw))
  assert m.solved(env).float().mean() > 0.4
