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


def test_a_state_comes_back_whole_and_a_reset_keeps_its_servo_targets(env) -> None:
  states, found = resets.propose_held(env)
  assert found.float().mean() > 0.8
  half = torch.arange(0, N, 2, device=env.device)
  before = resets.read_states(env)
  resets.write_states(env, half, states[half])
  env.action_manager.reset(half)
  env.sim.forward()
  after = resets.read_states(env)
  assert torch.allclose(after[half], states[half], atol=1e-5)
  assert torch.equal(after[1::2], before[1::2])  # the other envs are untouched
  act = env.action_manager.get_term("joint_pos")
  assert torch.allclose(act._goal[half], resets.split(states)["target"][half])


@pytest.mark.parametrize("family", list(resets.PROPOSE))
def test_a_kept_state_stays_put_and_is_not_solved(env, family: str) -> None:
  kept, met = resets.settled(env, family)
  assert len(kept) >= 4, met
  again = kept[torch.arange(N, device=env.device) % len(kept)]
  still = resets.hold(env, again, 15)
  ok = torch.stack(list(resets.check(env, family, again, still).values())).all(dim=0)
  assert ok.float().mean() > 0.9
  assert not (m.cap_in_mug(env) & ~m.fingers_on_cap(env).any(-1)).any()
  touching = m.fingers_on_cap(env).all(-1).float().mean()
  if family in ("goal", "held"):
    assert touching > 0.9
  if family == "near":
    assert 0.1 < touching < 0.9  # some closed on the cap, some still open


def test_letting_go_over_the_mug_solves_it(env) -> None:
  """What `goal` starts are for: from them, opening the jaw alone mostly succeeds."""
  kept, _ = resets.settled(env, "goal")
  start = kept[torch.arange(N, device=env.device) % len(kept)]
  resets.hold(env, start, 1)
  open_jaw = torch.zeros(N, 6, device=env.device)
  open_jaw[:, 5] = 0.5
  for i in range(30):
    env.step(open_jaw if i < 12 else torch.zeros_like(open_jaw))
  solved = m.cap_in_mug(env) & ~m.fingers_on_cap(env).any(-1)
  assert solved.float().mean() > 0.4
