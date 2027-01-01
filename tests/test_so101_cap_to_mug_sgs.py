"""The cap-to-mug task trained as SGS does: its sampler, its reward and its 10 Hz decisions
(agent_101's sim/real2sim and thirdparty/uwlab needed)."""

import ast
import json
from types import SimpleNamespace

import pytest
import torch
from conftest import get_test_device

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_cfgs as cfgs
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_mdp as m
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_resets as resets

N = 32


def make_env(cfg) -> ManagerBasedRlEnv:
  torch.manual_seed(0)
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  env.reset()
  return env


def save_bank(path, states, tags, made_for=None):
  bank = resets.uwlab("state_buffer").StateBuffer(
    len(states), resets.STATE_DIM, states.device
  )
  bank.add(states)
  bank.set_tag_names(["goal", "anywhere"])
  bank.set_tags(torch.arange(len(states)), states.new_tensor(tags))
  bank.save(str(path))
  path.with_suffix(".json").write_text(
    json.dumps({"twin": made_for or resets.twin_id()})
  )


def test_the_sampler_has_uwlabs_probabilities() -> None:
  nist = "source/uwlab_tasks/uwlab_tasks/manager_based/manipulation/nist/mdp/events.py"
  tree = ast.parse((twin.AGENT101 / "thirdparty/uwlab" / nist).read_text())
  theirs = [n for n in tree.body if getattr(n, "name", "") == "beta_sampling_probs"]
  scope: dict = {"torch": torch}
  exec(compile(ast.Module(theirs, []), nist, "exec"), scope)
  rates = torch.cat([torch.rand(500), torch.tensor([0.0, 0.5, 1.0])])
  for kw in ({}, {"kappa": 3.0, "temperature": 1.0, "eps": 1e-4}):
    ours = resets.beta_sampling_probs(rates, **kw)
    assert torch.equal(ours, scope["beta_sampling_probs"](rates, **kw))
    assert torch.isclose(ours.max(), ours[rates == 0.5][0])


def test_a_bank_made_for_another_twin_is_refused(tmp_path) -> None:
  save_bank(tmp_path / "b.pt", torch.zeros(2, resets.STATE_DIM), [0, 1], "another")
  with pytest.raises(ValueError, match="another twin"):
    resets.load_bank(tmp_path / "b.pt", "cpu")


def test_three_30_hz_steps_are_one_10_hz_step() -> None:
  envs = []
  for task in (cfgs.so101_cap_to_mug_env_cfg, cfgs.so101_cap_to_mug_sgs_env_cfg):
    cfg = task(play=True, num_envs=N)
    cfg.rewards, cfg.terminations, cfg.curriculum = {}, {}, {}
    cfg.actions["joint_pos"].scale = cfgs.ACTION_SCALE  # each task has its own unit
    envs.append(make_env(cfg))
  fast, slow = envs
  states, _ = resets.propose_held(fast)
  for env in envs:
    resets.write_states(env, torch.arange(N, device=env.device), states)
    env.action_manager.reset(None)
    env.sim.forward()
    # the friction the last episode left, which the first frame still has
    m.servo_friction(
      env, None, **env.event_manager.get_term_cfg("servo_friction").params
    )
  for _ in range(4):
    action = 2 * torch.rand(N, 6, device=fast.device) - 1
    for _ in range(3):
      fast.step(action)
    slow.step(action)
  target, friction, q = [], [], []
  for env in envs:
    act = env.action_manager.get_term("joint_pos")
    assert isinstance(act, m.IntegratedJointPositionAction)
    target.append(act.target)
    friction.append(env.sim.model.dof_frictionloss[:, :6])
    q.append(env.scene[m.ROBOT].data.joint_pos[:, :6])
  assert torch.equal(target[0], target[1])
  # medians: where the arm hits something, even two equal runs drift apart on the GPU
  assert (friction[0] - friction[1]).abs().median() < 1e-6
  assert (q[0] - q[1]).abs().median() < 1e-6
  fast.close()
  slow.close()


def test_in_the_first_stage_each_start_is_judged_on_its_own_part(monkeypatch) -> None:
  bank = SimpleNamespace(tags=torch.tensor([1, 0]), tag_names=["home", "goal"])
  starts = SimpleNamespace(func=SimpleNamespace(bank=bank, slots=torch.arange(2)))
  env = SimpleNamespace(event_manager=SimpleNamespace(get_term_cfg=lambda name: starts))
  # the cap is in the cup in both, and the arm of neither is home
  monkeypatch.setattr(resets.m, "solved", lambda env: torch.tensor([True, True]))
  monkeypatch.setattr(resets.m, "finished", lambda env: torch.tensor([False, False]))
  assert resets.part_done(env).tolist() == [True, False]
  func = {
    by_part: cfgs.so101_cap_to_mug_sgs_env_cfg(by_part=by_part).terminations["success"]
    for by_part in (True, False)
  }
  assert func[True].func is resets.part_done and func[False].func is m.finished


def test_success_pays_and_is_credited_to_the_state_it_started_from(tmp_path) -> None:
  """Two starts, the cap in the cup in one, and a policy that only turns the base home: it
  finishes that one and runs out of time in the other."""
  env = make_env(cfgs.so101_cap_to_mug_env_cfg(play=True, num_envs=N))
  at_rest = resets.read_states(env)[:1]
  turned = at_rest[:, :7].clone()
  turned[:, 0] += 0.6
  floor = twin.mug_dims()["floor"] + m.constants()["cap_h"] / 2 + 0.001
  xy = turned.new_tensor([[0.0, -0.30]])
  cap = resets._cap_pose(
    resets._on_table(xy, xy.new_tensor([floor])), turned.new_tensor([[1.0, 0, 0, 0]])
  )
  done = torch.cat([turned, turned[:, :6], cap, resets._mug_pose(xy)], -1)
  resets.hold(env, done.expand(N, -1), 15)
  assert m.solved(env).all() and not m.finished(env).any()
  turn = torch.zeros(N, 6, device=env.device)
  turn[:, 0] = -1.0
  env.close()

  save_bank(tmp_path / "b.pt", torch.cat([done, at_rest]), [0, 1])
  cfg = cfgs.so101_cap_to_mug_sgs_env_cfg(num_envs=N)
  cfg.events["start"].params["bank"] = str(tmp_path / "b.pt")
  cfg.episode_length_s = 2.0
  env = make_env(cfg)
  sampler = env.event_manager.get_term_cfg("start").func
  arm_ids = env.scene[m.ROBOT].find_joints(cfgs.ARM)[0]
  won, last = {0: 0, 1: 0}, torch.zeros_like(turn)
  for _ in range(45):
    slots = sampler.slots.clone()
    _, reward, _, _, _ = env.step(turn)
    success = env.termination_manager.get_term("success")
    for s in won:
      won[s] += int((success & (slots == s)).sum())
    # by hand, where no reset has touched the state since
    vel = env.scene[m.ROBOT].data.joint_vel[:, arm_ids]
    penalty = 1e-5 * turn.square().sum(1) + 1e-4 * (turn - last).square().sum(1)
    by_hand = -0.1 * (penalty + 1e-4 * vel.square().sum(1))
    same = ~env.reset_buf
    assert torch.allclose(reward[same], by_hand[same], atol=1e-5)
    assert (reward[success] > 9.9).all()  # 100 x the 0.1 s step
    last = torch.where(env.reset_buf[:, None], 0.0, turn)
  assert won[0] > 0 and won[1] == 0
  assert sampler.success_rate[0] > 0.8 and sampler.success_rate[1] == 0
  env.close()


def test_the_policy_sees_its_last_action_within_the_speed_limit() -> None:
  env = make_env(cfgs.so101_cap_to_mug_sgs_env_cfg(play=True, num_envs=2))
  action = torch.tensor([[5.0, -5.0, 1.0, 0.0, 0.5, -2.0]] * 2, device=env.device)
  obs = env.step(action)[0]
  assert torch.equal(obs["actor"][:, -6:], action.clamp(-2, 2))
  assert torch.equal(env.action_manager.action, action)  # seen cut, kept whole
  env.close()


def test_every_env_gets_its_own_bench() -> None:
  """-Dr: each env's arm, weights and surfaces differ, inside their ranges, and stay."""
  env = make_env(cfgs.so101_cap_to_mug_sgs_env_cfg(play=True, num_envs=256, vary=True))
  model, plain = env.sim.model, env.sim.get_default_field
  robot, cap, mug = (env.scene[n] for n in (m.ROBOT, m.CAP, m.MUG))
  dofs = robot.indexing.joint_v_adr[robot.find_joints(cfgs.ARM)[0]]
  acts = robot.actuators[0].global_ctrl_ids[:5]
  jaw_dof = robot.indexing.joint_v_adr[robot.find_joints("Jaw")[0]]
  jaw = robot.actuators[0].global_ctrl_ids[5:6]
  grams = [1e3 * model.body_mass[:, e.indexing.body_ids].sum(1) for e in (cap, mug)]
  table = robot.indexing.geom_ids[robot.find_geoms("table_top")[0]]
  drawn = {
    "kp": (
      model.actuator_gainprm[:, acts, 0] / plain("actuator_gainprm")[acts, 0],
      0.8,
      1.2,
    ),
    "damping": (model.dof_damping[:, dofs] / plain("dof_damping")[dofs], 0.8, 1.2),
    "gripper kp": (
      model.actuator_gainprm[:, jaw, 0] / plain("actuator_gainprm")[jaw, 0],
      0.5,
      2.0,
    ),
    "gripper damping": (
      model.dof_damping[:, jaw_dof] / plain("dof_damping")[jaw_dof],
      0.5,
      2.0,
    ),
    "friction": (m._state(env)["friction_gain"], 0.8, 1.2),
    "encoders": (robot.data.encoder_bias[:, :6].rad2deg(), -1.0, 1.0),
    "cap": (grams[0], 1.5, 3.0),
    "cup": (grams[1], 5.0, 18.0),
    "table": (
      model.geom_friction[:, table, 0] / plain("geom_friction")[table, 0],
      0.7,
      1.3,
    ),
  }
  for name, (x, low, high) in drawn.items():
    x = x.reshape(256, -1)
    margin = 0.1 * (high - low)
    assert (x.amin(0) >= low - 1e-4).all() and (x.amax(0) <= high + 1e-4).all(), name
    assert (x.amin(0) < low + margin).all() and (x.amax(0) > high - margin).all(), name
  # a servo's kp is its gain and its bias: one draw, or it would push at its target
  bias = model.actuator_biasprm[:, robot.actuators[0].global_ctrl_ids, 1]
  gain = model.actuator_gainprm[:, robot.actuators[0].global_ctrl_ids, 0]
  assert torch.equal(bias, -gain)
  # the friction rises with the load and is still the env's own
  before = m._state(env)["friction_gain"].clone()
  env.step(torch.zeros(256, 6, device=env.device))
  term = env.event_manager.get_term_cfg("servo_friction").params
  alone = model.dof_frictionloss[:, dofs[0]] / before[:, 0]
  assert (alone >= term["base"][0] - 1e-5).all()
  env.reset()
  assert torch.equal(m._state(env)["friction_gain"], before)
  env.close()


def test_every_env_gets_a_bent_cap_as_if_compiled_alone() -> None:
  cfg = cfgs.so101_cap_to_mug_sgs_env_cfg(play=True, num_envs=N, vary=True)
  env = make_env(cfg)
  mj, model = env.sim.mj_model, env.sim.model
  geom = mj.geom("cap0/cap0_collision").id
  names = [mj.mesh(int(i)).name for i in model.geom_dataid[:, geom]]
  assert len(set(names)) > 3
  for env_id, name in enumerate(names):
    bend = cfgs.CAP_BENDS[int(name.rsplit("bent", 1)[1])]
    alone = twin.cap_spec(name="cap0", bends=(bend,)).compile()
    g = alone.geom("cap0_collision").id
    for field in ("geom_pos", "geom_rbound", "geom_aabb"):
      want = torch.tensor(getattr(alone, field)[g], dtype=torch.float32).flatten()
      got = getattr(model, field)[env_id, geom].cpu().flatten()
      assert torch.allclose(got, want, atol=1e-5), (bend, field, got, want)
