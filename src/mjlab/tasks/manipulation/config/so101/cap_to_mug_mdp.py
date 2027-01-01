"""Cap-to-mug on the agent_101 digital twin: the MDP terms.

The task the pi0.5 policies were collected and scored on ("Put the cap into the red
cup"): one cap and the mug on the mat, drawn as the twin draws a live layout; pick the
cap, carry it over the rim, drop it in, go back to the rest pose and stay there.

Everything physical comes from the twin (asset_zoo/robots/so_arm101/twin.py): the
scene, the cap and mug dimensions, the table height and tilt, the rest pose, the
layout sampler's ranges and clearances (real2sim/live/layouts.py), and the success
test (real2sim/metrics.py cap_in_mug). They are read once, on first use, so importing
this module does not need agent_101.

Frames: the twin's. The arm's base is at each env's origin with forward along -y; the
table top is at table_z (+ the fitted tilt) in that frame.
"""

from __future__ import annotations

import functools
import importlib
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.utils.lab_api.math import quat_apply, quat_inv

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.sensor import ContactSensor

ROBOT, CAP, MUG = "robot", "cap0", "mug"
GRASP_SITE = "grasp_site"
HOME_RAD = 0.3  # arm_to_rest within this is "home": the success metric and reward_home
FLIP_X = (0.0, 1.0, 0.0, 0.0)  # an open-side-up cap: the twin's _FLIP_X (objects.py)


@functools.cache
def constants() -> dict:
  """The twin's numbers, in SI units and URDF radians (CPU floats / numpy)."""
  t, sc = twin.twin(), twin.scene()
  cap, mug = sc.cap_dims(), twin.mug_dims()
  mug_r0, mug_slope = t.objects.mug_cavity(mug)
  rest = sc.units().to_urdf(np.asarray(t.layouts.rest_state(sc))[None])[0]
  kin = importlib.import_module("real2sim.kinematics")
  tilt = sc["table"].get("tilt") or (0.0, 0.0)
  lay = t.layouts
  return {
    "cap_h": float(cap["height"]),
    "cap_d": float(cap["diameter"]),
    "mug_ri": float(mug["outer_diameter"] / 2 - mug["wall"]),  # of the opening
    "mug_r0": float(mug_r0),  # the cavity's radius is mug_r0 + mug_slope * z
    "mug_slope": float(mug_slope),
    "mug_ro": float(mug.get("cup", {}).get("lip_diameter", mug["outer_diameter"]) / 2),
    "mug_handle": "handle" in mug,
    "mug_floor": float(mug["floor"]),
    "mug_h": float(mug["height"]),
    "table_z": float(sc.table_z()),
    "tilt": (float(tilt[0]), float(tilt[1])),
    "rest": np.asarray(rest, dtype=float),
    "rest_tip_xy": np.asarray(kin.fingertips(rest)["mid"][:2], dtype=float),
    "cap_r": tuple(lay.CAP_R),
    "mug_r": tuple(lay.MUG_R),
    "azimuth": math.radians(lay.AZIMUTH_DEG),
    "x_min": float(lay.X_MIN),
    "cap_mug": float(lay.CAP_MUG_CLEARANCE),
    "rest_clear": float(lay.REST_CLEARANCE),
  }


def rest_joint_pos() -> dict[str, float]:
  """The rest pose as an entity joint_pos dict (the arm starts every episode here)."""
  names = twin.twin().units.URDF_JOINTS
  return {n: float(v) for n, v in zip(names, constants()["rest"], strict=True)}


def _table_z(xy: torch.Tensor) -> torch.Tensor:
  c = constants()
  return c["table_z"] + c["tilt"][0] * xy[..., 0] + c["tilt"][1] * xy[..., 1]


# --- action -----------------------------------------------------------------------


@dataclass(kw_only=True)
class IntegratedJointPositionActionCfg(BaseActionCfg):
  """target = previous target + scale * action, clamped to the joint limits.

  mjlab's RelativeJointPositionAction adds the delta to the MEASURED position, so a
  zero action leaves no restoring torque and the arm sags under gravity: "stay still"
  cannot be said. Integrating the TARGET is what a teleop leader or a policy sends the
  real servos: an absolute goal every 30 Hz frame, held until the next one. A zero
  action holds it. Reset puts the target at `start`: the entity's default joint pose (the
  twin's rest pose), or what a reset event that puts the arm elsewhere wrote there.
  `target_limits` narrows the clamp for named joints (rad), within their joint limits.

  THE SERVO'S GOAL PATH, as real2sim.live's OnlineGoals applies it to every command
  (and check_twin's GoalStream to every replayed one): a target takes effect
  `dead_time_frames` after it was sent, drawn per episode uniform in that range (the
  identified servo: twin.servo_goal_path), and the firmware slews toward it at
  `max_velocity` rad/s. (0, 0) and None send the target to the actuators at once.

  `frames`: the 30 Hz targets one decision sends, the same step each time. With 3 (and
  three frames of decimation) the policy decides at 10 Hz and the servos see no change.
  """

  frames: int = 1
  target_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
  dead_time_frames: tuple[float, float] = (0.0, 0.0)
  max_velocity: float | None = None

  def build(self, env: ManagerBasedRlEnv) -> IntegratedJointPositionAction:
    return IntegratedJointPositionAction(self, env)


SENT_FRAMES = 6  # targets kept per env: dead times up to SENT_FRAMES - 1 frames


def frames_back(dead: torch.Tensor, substep: int, decimation: int) -> torch.Tensor:
  """Which sent target acts at this substep, counted back from the newest (0). One
  sent at frame k - j acts from k - j + dead on (OnlineGoals: t_push + dead_time, the
  same 1e-9 tolerance), so at time k + substep / decimation it is the smallest such j."""
  j = torch.ceil(dead - substep / decimation - 1e-9)
  return j.clamp(0, SENT_FRAMES - 1).long()


class IntegratedJointPositionAction(BaseAction):
  def __init__(self, cfg: IntegratedJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    ids = self._target_ids
    self.start = self._entity.data.default_joint_pos[:, ids].clone()
    self._target = self.start.clone()
    limits = self._entity.data.joint_pos_limits[:, ids].clone()
    for name, (lo, hi) in cfg.target_limits.items():
      i = self._target_names.index(name)
      limits[:, i, 0] = limits[:, i, 0].clamp(min=lo)
      limits[:, i, 1] = limits[:, i, 1].clamp(max=hi)
    self._lo, self._hi = limits[..., 0], limits[..., 1]
    assert cfg.dead_time_frames[1] <= SENT_FRAMES - 1, cfg.dead_time_frames
    self._sent = self._target[:, None].repeat(1, SENT_FRAMES, 1)  # oldest first
    self._dead = torch.zeros(self.num_envs, device=self.device)
    self._dead_range = cfg.dead_time_frames
    self._goal = self._target.clone()  # the firmware's slewed target
    self._slew = None if cfg.max_velocity is None else cfg.max_velocity * env.physics_dt
    self._rows = torch.arange(self.num_envs, device=self.device)
    assert env.cfg.decimation % cfg.frames == 0, (env.cfg.decimation, cfg.frames)
    self._substep, self._decimation = 0, env.cfg.decimation // cfg.frames

  @property
  def target(self) -> torch.Tensor:
    return self._target

  def process_actions(self, actions: torch.Tensor) -> None:
    super().process_actions(actions)  # raw -> scale (+ clip): a per-frame delta
    self._substep = 0

  def _send(self) -> None:
    self._target = torch.clamp(
      self._target + self._processed_actions, self._lo, self._hi
    )
    self._sent = torch.cat([self._sent[:, 1:], self._target[:, None]], dim=1)

  def apply_actions(self) -> None:
    substep = self._substep % self._decimation
    if substep == 0:
      # The env's "step" events run once per decision; the friction is due every frame.
      if self._substep > 0:
        friction = self._env.event_manager.get_term_cfg("servo_friction")
        friction.func(self._env, None, **friction.params)
      self._send()
    j = frames_back(self._dead, substep, self._decimation)
    goal = self._sent[self._rows, SENT_FRAMES - 1 - j]
    if self._slew is not None:
      goal = torch.clamp(goal, self._goal - self._slew, self._goal + self._slew)
    self._goal = goal
    self._entity.set_joint_position_target(goal, joint_ids=self._target_ids)
    self._substep += 1

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    self._target[env_ids] = self.start[env_ids]
    # until the first command acts, the servo holds the start pose (OnlineGoals' q0)
    self._sent[env_ids] = self._target[env_ids][:, None]
    self._goal[env_ids] = self._target[env_ids]
    lo, hi = self._dead_range
    self._dead[env_ids] = lo + (hi - lo) * torch.rand_like(self._dead[env_ids])


# --- the servos' friction ----------------------------------------------------------


@requires_model_fields("dof_frictionloss")
def servo_friction(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  base: list[float],
  per_load: list[float],
) -> None:
  """Every frame: friction = base + per_load |gravity torque|, as the twin's engines set it
  (servo.py ServoModel.friction). Mode "step", so an env's first frame still has the
  friction of where the last episode ended."""
  robot: Entity = env.scene[ROBOT]
  names = list(twin.twin().units.URDF_JOINTS)
  dofs = robot.indexing.joint_v_adr[robot.find_joints(names, preserve_order=True)[0]]
  load = env.sim.data.qfrc_bias[:, dofs].abs()
  friction = load.new_tensor(base) + load * load.new_tensor(per_load)
  env.sim.model.dof_frictionloss[:, dofs] = friction * _state(env)["friction_gain"]


def vary_servo_friction(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, gain: tuple[float, float]
) -> None:
  """Startup event: a factor per env and servo, which servo_friction applies."""
  del env_ids  # all of them
  _state(env)["friction_gain"].uniform_(*gain)


@requires_model_fields("actuator_gainprm", "actuator_biasprm", "dof_damping")
def vary_gripper(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, gain: tuple[float, float]
) -> None:
  """Startup event, after the ones for every servo: the gripper's stiffness and its damping
  (the servo's and the joint's, which set its speed), a factor each, even in log."""
  del env_ids  # all of them
  robot: Entity = env.scene[ROBOT]
  model, plain = env.sim.model, env.sim.get_default_field
  joint = robot.indexing.joint_ids[robot.find_joints("Jaw")[0][0]]
  dof = env.sim.mj_model.jnt_dofadr[int(joint)]
  act = int((env.sim.mj_model.actuator_trnid[:, 0] == int(joint)).nonzero()[0][0])
  low, high = (math.log(x) for x in gain)
  kp, kd = torch.empty(2, env.num_envs, device=env.device).uniform_(low, high).exp()
  model.actuator_gainprm[:, act, 0] = plain("actuator_gainprm")[act, 0] * kp
  model.actuator_biasprm[:, act, 1] = plain("actuator_biasprm")[act, 1] * kp
  model.actuator_biasprm[:, act, 2] = plain("actuator_biasprm")[act, 2] * kd
  model.dof_damping[:, dof] = plain("dof_damping")[dof] * kd


@requires_model_fields(
  "geom_dataid", "geom_pos", "geom_quat", "geom_rbound", "geom_aabb"
)
def vary_cap_bend(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """Startup event: each env one of the cap's bent shapes (twin.cap_spec's `bends`)."""
  del env_ids  # all of them
  m, model = env.sim.mj_model, env.sim.model
  geom = m.geom(f"{CAP}/{CAP}_collision").id
  ids = [i for i in range(m.nmesh) if m.mesh(i).name.startswith(f"{CAP}/{CAP}_bent")]
  rows = []
  for i in ids:  # what the compiler works out for a geom from its mesh
    v = m.mesh_vert[m.mesh_vertadr[i] :][: m.mesh_vertnum[i]]
    low, high = v.min(0), v.max(0)
    box = [(low + high) / 2, (high - low) / 2]
    reach = [np.linalg.norm(np.maximum(-low, high))]
    rows.append(np.concatenate([m.mesh_pos[i], m.mesh_quat[i], reach, *box]))
  pick = torch.randint(len(ids), (env.num_envs,), device=env.device)
  shape = torch.tensor(np.stack(rows), dtype=torch.float32, device=env.device)[pick]
  model.geom_dataid[:, geom] = torch.tensor(ids, device=env.device)[pick].int()
  model.geom_pos[:, geom], model.geom_quat[:, geom] = shape[:, :3], shape[:, 3:7]
  model.geom_rbound[:, geom] = shape[:, 7]
  model.geom_aabb[:, geom] = shape[:, 8:].view(-1, 2, 3)


# --- state helpers -------------------------------------------------------------------


def _origins(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene.env_origins


def cap_centre_w(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Centre of the cap's cylinder (world): origin + R z * h / 2 (objects.cap_centre)."""
  cap: Entity = env.scene[CAP]
  z = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand_as(
    cap.data.root_link_pos_w
  )
  axis = quat_apply(cap.data.root_link_quat_w, z)
  return cap.data.root_link_pos_w + axis * constants()["cap_h"] / 2


def cap_axis_z(env: ManagerBasedRlEnv) -> torch.Tensor:
  """z of the cap's axis: +1 standing closed side up, -1 open side up."""
  cap: Entity = env.scene[CAP]
  z = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand_as(
    cap.data.root_link_pos_w
  )
  return quat_apply(cap.data.root_link_quat_w, z)[:, 2]


def cap_in_mug_local(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The cap centre in the mug's frame (metrics.cap_in_mug's `local`)."""
  mug: Entity = env.scene[MUG]
  d = cap_centre_w(env) - mug.data.root_link_pos_w
  return quat_apply(quat_inv(mug.data.root_link_quat_w), d)


def cap_in_mug(env: ManagerBasedRlEnv, margin: float = 0.0) -> torch.Tensor:
  """The twin's success test (metrics.cap_in_mug): the cap centre inside the cavity,
  radius < inner radius - margin, between the floor and the rim."""
  c = constants()
  local = cap_in_mug_local(env)
  r = torch.linalg.norm(local[:, :2], dim=-1)
  return (
    (r < c["mug_r0"] + c["mug_slope"] * local[:, 2] - margin)
    & (local[:, 2] >= c["mug_floor"] - 1e-4)
    & (local[:, 2] <= c["mug_h"])
  )


def metric_cap_in_mug(env: ManagerBasedRlEnv) -> torch.Tensor:
  return cap_in_mug(env).float()


def metric_cap_in_mug_and_home(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (cap_in_mug(env) & (arm_to_rest(env) < HOME_RAD)).float()


def metric_grip_cam_low(env: ManagerBasedRlEnv, margin: float = 0.02) -> torch.Tensor:
  """1 while the grip camera is within `margin` of the table. Nothing in the twin stops
  it: rolled under, it went a median 5 mm below the table surface (iteration 12299)."""
  m = env.sim.mj_model
  cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, f"{ROBOT}/grip")
  p = env.sim.data.cam_xpos[:, cam]
  return (p[:, 2] - _table_z(p[:, :2] - _origins(env)[:, :2]) < margin).float()


def rim_centre_w(env: ManagerBasedRlEnv) -> torch.Tensor:
  mug: Entity = env.scene[MUG]
  z = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand_as(
    mug.data.root_link_pos_w
  )
  return (
    mug.data.root_link_pos_w
    + quat_apply(mug.data.root_link_quat_w, z) * constants()["mug_h"]
  )


def ee_pos_w(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot: Entity = env.scene[ROBOT]
  sid = robot.find_sites(GRASP_SITE)[0]
  return robot.data.site_pos_w[:, sid].squeeze(1)


def fingers_on_cap(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(B, 2): the fixed and the moving finger each touching the cap."""
  out = []
  for name in ("fixed_finger_cap", "moving_finger_cap"):
    s: ContactSensor = env.scene[name]
    assert s.data.found is not None
    out.append(s.data.found.reshape(env.num_envs, -1).gt(0).any(dim=-1))
  return torch.stack(out, dim=-1)


def lift_height(env: ManagerBasedRlEnv) -> torch.Tensor:
  """How far the cap centre is above where it rests on the table."""
  c = cap_centre_w(env)
  return c[:, 2] - (
    _table_z(c[:, :2] - _origins(env)[:, :2]) + constants()["cap_h"] / 2
  )


def arm_to_rest(env: ManagerBasedRlEnv) -> torch.Tensor:
  """|q - rest| over the five arm joints (the jaw excluded), rad."""
  robot: Entity = env.scene[ROBOT]
  rest = torch.as_tensor(
    constants()["rest"][:5], dtype=torch.float32, device=env.device
  )
  return torch.linalg.norm(robot.data.joint_pos[:, :5] - rest, dim=-1)


# --- layouts (events) ----------------------------------------------------------------


def _polar(n: int, r_range, k: int, device) -> torch.Tensor:
  """(n, k, 2) candidates: layouts._polar's distribution, r and azimuth uniform."""
  c = constants()
  r = torch.empty(n, k, device=device).uniform_(*r_range)
  a = torch.empty(n, k, device=device).uniform_(-c["azimuth"], c["azimuth"])
  return torch.stack([r * torch.sin(a), -r * torch.cos(a)], dim=-1)


def _first_valid(
  cand: torch.Tensor, ok: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  idx = torch.argmax(ok.int(), dim=1)
  pick = cand[torch.arange(cand.shape[0], device=cand.device), idx]
  return pick, ok.any(dim=1)


def sample_layouts(n: int, device, p_open: float, max_cap_mug: float | None = None):
  """One cap and the mug per env, as layouts.random draws them (n_caps=1): the mug
  0.16-0.30 m and the cap 0.14-0.34 m out, within 70 deg of straight ahead, x >= -0.27;
  the cap >= 10 cm from the mug and >= 7 cm from the resting fingertips, the mug
  clear of them by 7 + 4.5 cm. max_cap_mug (curriculum) also caps the cap-mug distance.
  Returns cap_xy, open (bool), mug_xy, handle_yaw (rad)."""
  c = constants()
  tip = torch.as_tensor(c["rest_tip_xy"], dtype=torch.float32, device=device)
  mug_c = _polar(n, c["mug_r"], 32, device)
  mug_ok = (mug_c[..., 0] >= c["x_min"]) & (
    torch.linalg.norm(mug_c - tip, dim=-1) >= c["rest_clear"] + 0.045
  )
  mug, ok_m = _first_valid(mug_c, mug_ok)
  cap_c = _polar(n, c["cap_r"], 128, device)
  dist = torch.linalg.norm(cap_c - mug[:, None], dim=-1)
  cap_ok = (
    (cap_c[..., 0] >= c["x_min"])
    & (dist >= c["cap_mug"])
    & (torch.linalg.norm(cap_c - tip, dim=-1) >= c["rest_clear"])
  )
  if max_cap_mug is not None:
    cap_ok &= dist <= max(max_cap_mug, c["cap_mug"] + 0.01)
  cap, ok_c = _first_valid(cap_c, cap_ok)
  if not bool((ok_m & ok_c).all()):  # vanishingly rare with 32 x 128 candidates
    bad = ~(ok_m & ok_c)
    cap[bad] = torch.tensor([0.0, -0.22], device=device)
    mug[bad] = torch.tensor([0.15, -0.20], device=device)
  is_open = torch.rand(n, device=device) < p_open
  yaw = torch.empty(n, device=device).uniform_(-math.pi, math.pi)
  return cap, is_open, mug, yaw


def reset_layout(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  p_open: float = 0.0,
  max_cap_mug: float | None = None,
) -> None:
  """Place the cap and the mug as layouts.random + objects.cap_pose / mug_pose would:
  resting on the (tilted) table, an open-up cap flipped about x, the mug yawed by its
  handle angle. Also records the episode's starting mug position."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  c = constants()
  n = len(env_ids)
  dev = env.device
  st = _state(env)
  cap_xy, is_open, mug_xy, yaw = sample_layouts(n, dev, p_open, max_cap_mug)
  origin = _origins(env)[env_ids]
  cap_z = _table_z(cap_xy) + torch.where(is_open, c["cap_h"], 0.0)
  cap_q = torch.zeros(n, 4, device=dev)
  cap_q[:, 0] = 1.0
  cap_q[is_open] = torch.tensor(FLIP_X, device=dev)
  cap_state = torch.zeros(n, 13, device=dev)
  cap_state[:, :3] = origin + torch.cat([cap_xy, cap_z[:, None]], dim=-1)
  cap_state[:, 3:7] = cap_q
  mug_state = torch.zeros(n, 13, device=dev)
  mug_state[:, :3] = origin + torch.cat([mug_xy, _table_z(mug_xy)[:, None]], dim=-1)
  mug_state[:, 3] = torch.cos(yaw / 2)
  mug_state[:, 6] = torch.sin(yaw / 2)
  env.scene[CAP].write_root_state_to_sim(cap_state, env_ids=env_ids)
  env.scene[MUG].write_root_state_to_sim(mug_state, env_ids=env_ids)
  st["mug_xy0"][env_ids] = mug_xy


def _state(env: ManagerBasedRlEnv) -> dict:
  st = getattr(env, "_cap_to_mug", None)
  if st is None:
    st = {
      "mug_xy0": torch.zeros(env.num_envs, 2, device=env.device),
      "friction_gain": torch.ones(env.num_envs, 6, device=env.device),
    }
    env._cap_to_mug = st  # type: ignore[attr-defined]
  return st


# --- observations ----------------------------------------------------------------------


def obs_joint_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Joint positions relative to the rest pose (rad), as the encoders read them: off by
  their calibration error where the task varies it."""
  robot: Entity = env.scene[ROBOT]
  rest = torch.as_tensor(constants()["rest"], dtype=torch.float32, device=env.device)
  return robot.data.joint_pos_biased[:, :6] - rest


def obs_joint_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot: Entity = env.scene[ROBOT]
  return robot.data.joint_vel[:, :6]


def obs_ee(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The grasp site in the base frame (base = env origin, unrotated)."""
  return ee_pos_w(env) - _origins(env)


def obs_cap_from_ee(env: ManagerBasedRlEnv) -> torch.Tensor:
  return cap_centre_w(env) - ee_pos_w(env)


def obs_rim_from_ee(env: ManagerBasedRlEnv) -> torch.Tensor:
  return rim_centre_w(env) - ee_pos_w(env)


def obs_cap_from_rim(env: ManagerBasedRlEnv) -> torch.Tensor:
  return cap_centre_w(env) - rim_centre_w(env)


def obs_cap_up(env: ManagerBasedRlEnv) -> torch.Tensor:
  return cap_axis_z(env)[:, None]


def obs_handle(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The mug's yaw as (cos, sin): where its handle is. The party cup has none and looks
  the same from every side, so there it is always (1, 0)."""
  q = env.scene[MUG].data.root_link_quat_w
  if not constants()["mug_handle"]:
    return torch.tensor([1.0, 0.0], device=q.device).expand(len(q), 2)
  yaw = 2 * torch.atan2(q[:, 3], q[:, 0])
  return torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)


def obs_fingers_on_cap(env: ManagerBasedRlEnv) -> torch.Tensor:
  return fingers_on_cap(env).float()


def surface_points(m: mujoco.MjModel, body: str, n: int, seed: int = 0) -> np.ndarray:
  """(n, 3) points drawn uniformly by area over the visual meshes (geom group 2) of
  `body`, in the body frame."""
  b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
  tris = []
  for g in np.flatnonzero((m.geom_bodyid == b) & (m.geom_group == 2)):
    mid = m.geom_dataid[g]
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mid < 0:
      continue
    v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
    f = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[g])
    tris.append((v @ rot.reshape(3, 3).T + m.geom_pos[g])[f])
  t = np.concatenate(tris)  # (F, 3 corners, 3)
  area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=-1)
  rng = np.random.default_rng(seed)
  i = rng.choice(len(t), n, p=area / area.sum())
  u, w = rng.random((2, n, 1))
  flip = u + w > 1  # fold the square onto the triangle
  u, w = np.where(flip, 1 - u, u), np.where(flip, 1 - w, w)
  return t[i, 0] + u * (t[i, 1] - t[i, 0]) + w * (t[i, 2] - t[i, 0])


class obs_points:
  """(B, n_cap + n_mug, 5): points on the cap's and the mug's visual surfaces in the
  gripper body frame (dm), then a one-hot of which object. Each call draws a fresh subset
  of a fixed bank of surface samples per object, plus Gaussian noise (m). The whole
  surface, hidden faces included: geometry, not a camera's view."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    m, dev = env.sim.mj_model, env.device
    bank = cfg.params.get("bank", 2048)
    self._banks = [
      torch.tensor(surface_points(m, f"{o}/{o}", bank, seed=i), device=dev).float()
      for i, o in enumerate((CAP, MUG))
    ]
    self._gripper = env.scene[ROBOT].find_bodies("gripper")[0][0]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    n_cap: int = 128,
    n_mug: int = 256,
    noise: float = 0.0,
    bank: int = 2048,
  ) -> torch.Tensor:
    del bank  # used by __init__
    robot: Entity = env.scene[ROBOT]
    g_pos = robot.data.body_link_pos_w[:, self._gripper]
    g_inv = quat_inv(robot.data.body_link_quat_w[:, self._gripper])
    nb, out = g_pos.shape[0], []
    for k, (obj, n) in enumerate(((CAP, n_cap), (MUG, n_mug))):
      data = env.scene[obj].data
      bank_k = self._banks[k]
      p = bank_k[torch.randint(len(bank_k), (nb, n), device=env.device)]
      p = quat_apply(data.root_link_quat_w[:, None].expand(nb, n, 4), p)
      p = p + (data.root_link_pos_w - g_pos)[:, None]
      p = quat_apply(g_inv[:, None].expand(nb, n, 4), p)
      if noise > 0:
        p = p + noise * torch.randn_like(p)
      one_hot = torch.zeros(nb, n, 2, device=env.device)
      one_hot[..., k] = 1.0
      out.append(torch.cat([10.0 * p, one_hot], dim=-1))
    return torch.cat(out, dim=1)


# --- rewards -------------------------------------------------------------------------


# Where the cap centre sits in the gripper frame (m) when a grasp holds it: the medians of
# two clean runs' two-finger grasps (x +6.5/+6.6, y -2.3/-2.3, z -93.2/-95.2 mm).
GRASP_POINT = (0.0065, -0.0023, -0.094)


def reward_reach(env: ManagerBasedRlEnv, std: float = 0.05) -> torch.Tensor:
  """Bring the cap to GRASP_POINT, where a grasp holds it (until it is in the mug).

  Aimed at the grasp site, the fingertips, reach peaked with the gripper hovering on the
  cap and fell as it went down around it: a clean run hovered there, jaw open, the cap
  14 mm short of the grasp, for 900 iterations and never grasped."""
  target = torch.tensor(GRASP_POINT, device=env.device)
  d = torch.linalg.norm(cap_in_gripper(env) - target, dim=-1)
  return (1 - torch.tanh(d / std)) * (~cap_in_mug(env)).float()


def jaw_open(env: ManagerBasedRlEnv) -> torch.Tensor:
  """0 with the jaw at its lower (closed) limit, 1 at its upper (open) one."""
  robot: Entity = env.scene[ROBOT]
  jaw = robot.joint_names.index("Jaw")
  lo, hi = robot.data.soft_joint_pos_limits[:, jaw].unbind(-1)
  return (robot.data.joint_pos[:, jaw] - lo) / (hi - lo)


# The cap centre in the gripper frame (m) while both fingers held it in a clean run
# (5336 samples, 1-99%): x +3..+7 mm, y -9..+4, z -102..-79. The box widens that toward
# the moving finger, which closes along -x from up to +86 mm open: a cap in it is between
# the fingers, and with the jaw shut nothing but a grasp can put it there. z stops 6 mm
# short of the fingertips (-104): a run that pinched the cap at z -100 dropped it in
# 82-90% of scripted lifts and never lifted, while grasps at a median -95 carried it.
GRASP_BOX = ((0.0, 0.05), (-0.012, 0.012), (-0.098, -0.075))


def cap_in_gripper(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(B, 3) the cap centre in the gripper body frame."""
  robot: Entity = env.scene[ROBOT]
  g = robot.find_bodies("gripper")[0][0]
  d = cap_centre_w(env) - robot.data.body_link_pos_w[:, g]
  return quat_apply(quat_inv(robot.data.body_link_quat_w[:, g]), d)


def cap_between_fingers(env: ManagerBasedRlEnv) -> torch.Tensor:
  loc = cap_in_gripper(env)
  inside = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  for k, (lo, hi) in enumerate(GRASP_BOX):
    inside &= (loc[:, k] > lo) & (loc[:, k] < hi)
  return inside


def reward_close(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Close the jaw while the cap is between the fingers.

  Reach alone is maximised with the jaw wide open, and without this the teacher sat
  there: at iteration 2300 the grasp site was 7 mm from the cap with the jaw at its
  open limit all episode, so the moving finger never touched and grasp never paid.
  Gated by distance to the cap instead, clean runs shut the jaw on air 1.8 mm above it
  and then 15 mm beside it, and never grasped."""
  between = cap_between_fingers(env) & ~cap_in_mug(env)
  return between.float() * (1 - jaw_open(env))


def reward_release(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Let go once the cap is in the mug: full once no finger touches it, and until then the
  jaw's opening, as a gradient toward that.

  Letting go earned nothing, and moving off with the cap gripped pulls it back out: run
  4's teacher had the cap in by 2 s and held it, jaw shut, for the other 18 s. Paying
  for the opening alone asked for a wide jaw: the clean run held the cap 5.8 cm inside
  the mug, where opening fully tipped the mug in 22% of scripted tries and jammed at
  0.42, while the fingers had already left the cap."""
  free = ~fingers_on_cap(env).any(dim=-1)
  return cap_in_mug(env).float() * torch.where(free, 1.0, jaw_open(env))


def reward_grasp(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Both fingers on the cap, with it deep enough between them to hold (GRASP_BOX)."""
  held = fingers_on_cap(env).all(dim=-1) & cap_between_fingers(env)
  return held.float() * (~cap_in_mug(env)).float()


def reward_lift(env: ManagerBasedRlEnv, clearance: float = 0.03) -> torch.Tensor:
  """Held and raised, up to the rim plus `clearance` (the rim is 12 cm up)."""
  target = constants()["mug_h"] + clearance
  held = fingers_on_cap(env).all(dim=-1)
  # Not once it is in the mug: holding it there paid ~1.2 and the teacher never let go.
  frac = torch.clamp(lift_height(env) / target, 0.0, 1.0)
  return held.float() * frac * (~cap_in_mug(env)).float()


def over_opening(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The whole cap within the mug's opening in xy (at any height above its floor)."""
  c = constants()
  r = torch.linalg.norm(cap_in_mug_local(env)[:, :2], dim=-1)
  return r < c["mug_ri"] - c["cap_d"] / 2


def reward_carry(env: ManagerBasedRlEnv, std: float = 0.08) -> torch.Tensor:
  """Over the rim and closing on the mug's axis: the cap's underside above the rim
  (or the cap over the opening, so the reward does not drop out on the way in), its
  centre's xy toward the rim centre's."""
  cap_c, rim = cap_centre_w(env), rim_centre_w(env)
  above = (cap_c[:, 2] - constants()["cap_h"] / 2) > rim[:, 2] + 0.005
  d = torch.linalg.norm(cap_c[:, :2] - rim[:, :2], dim=-1)
  return (above | over_opening(env)).float() * (1 - torch.tanh(d / std))


def reward_lower(env: ManagerBasedRlEnv, std: float = 0.05) -> torch.Tensor:
  """Over the opening, bring the cap down to the rim; full once its centre is inside.

  Without it nothing pays for the descent: the iteration-2999 teacher held the cap over
  the opening a median 84 mm above the rim for 91% of the episode, and never in."""
  dz = cap_in_mug_local(env)[:, 2] - constants()["mug_h"]
  return over_opening(env).float() * (1 - torch.tanh(dz.clamp(min=0.0) / std))


def reward_in_mug(env: ManagerBasedRlEnv) -> torch.Tensor:
  return cap_in_mug(env).float()


# height 0.12 and side 0.065: the clean teacher parked 4.9 cm above the rim and 1 cm past
# the wall, where the straight way home tipped the mug in 74% of scripted tries (23% got
# home); lifted to 12 cm first, 25% (75% home), while 10 cm sideways at that height still
# tipped it in 69%. Rest is 7.0+ cm past the wall in every layout, so stays clear.
def reward_clear(
  env: ManagerBasedRlEnv,
  height: float = 0.12,
  side: float = 0.065,
  from_floor: bool = False,
) -> torch.Tensor:
  """Once the cap is in the mug: the grasp site clear of the mug, `height` above its rim
  or `side` beyond its outer wall, so the way home is free (and stays paid on it).
  `from_floor` counts the height from the mug's floor instead (full at the same point),
  so the climb out of the mug pays; reward_home's gate keeps the rim-based one.

  After letting go the lowest finger piece sat 3 mm above the rim (iteration 6600), where
  every move toward rest catches the mug, and the arm stayed ~3 rad from home. With the
  servo dead time a run let go with the site 9-10.5 cm below the rim, where the rim-based
  height is 0 all the way up, and never climbed out (lifted out by script, 90% got home)."""
  ee, rim = ee_pos_w(env), rim_centre_w(env)
  base = constants()["mug_h"] if from_floor else 0.0
  up = ((ee[:, 2] - rim[:, 2] + base) / (height + base)).clamp(0.0, 1.0)
  r = torch.linalg.norm(ee[:, :2] - rim[:, :2], dim=-1)
  out = ((r - constants()["mug_ro"]) / side).clamp(0.0, 1.0)
  return cap_in_mug(env).float() * torch.maximum(up, out)


# std 3.0, not 0.3: with the cap in the mug the arm is a median 3.09 rad from rest
# (iteration 3500), where a 0.3 kernel is ~0, so going home earned nothing on the way.
def reward_home(env: ManagerBasedRlEnv, std: float = 3.0) -> torch.Tensor:
  """With the cap in the mug: back to the rest pose, and still once there (the behaviour
  the operator corrected for in the DAgger rounds)."""
  robot: Entity = env.scene[ROBOT]
  still = torch.exp(-torch.linalg.norm(robot.data.joint_vel[:, :5], dim=-1))
  d = arm_to_rest(env)
  near = 1 - torch.tanh(d / std)
  # Stillness is a bonus at home, not a factor: as a factor, arriving while still moving
  # cut the reward, and the teacher stopped a median 0.68 rad short (iteration 10800).
  # Scaled by reward_clear (which carries the cap-in-mug gate): from the rim the straight
  # joint-space way home tipped the mug in 79% of scripted tries, lifted 5 cm first in 14%.
  return reward_clear(env) * (near + (d < HOME_RAD).float() * still)


def penalty_action_excess(env: ManagerBasedRlEnv, n: int, limit: float) -> torch.Tensor:
  """Sum over the first n raw actions of (|a| - limit)^2 where |a| > limit: the push past
  the largest step the clip lets through, which only holds a target against a clamp."""
  a = env.action_manager.action[:, :n]
  return torch.sum(torch.square((a.abs() - limit).clamp(min=0)), dim=1)


def ended_by(env: ManagerBasedRlEnv, terms: tuple[str, ...]) -> torch.Tensor:
  """1 on the step that any of these termination terms ends."""
  done = [env.termination_manager.get_term(t) for t in terms]
  return torch.stack(done).any(dim=0).float()


def penalty_mug_moved(env: ManagerBasedRlEnv) -> torch.Tensor:
  """How far the mug has been pushed from where it started (m)."""
  mug_xy = env.scene[MUG].data.root_link_pos_w[:, :2] - _origins(env)[:, :2]
  return torch.linalg.norm(mug_xy - _state(env)["mug_xy0"], dim=-1)


# --- terminations ---------------------------------------------------------------------


def mug_tipped(env: ManagerBasedRlEnv, min_up: float = 0.7) -> torch.Tensor:
  q = env.scene[MUG].data.root_link_quat_w
  z = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(q.shape[0], 3)
  return quat_apply(q, z)[:, 2] < min_up


def solved(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The task done: the cap in the mug, no finger on it, the mug upright."""
  free = ~fingers_on_cap(env).any(dim=-1)
  return cap_in_mug(env) & free & ~mug_tipped(env, 0.95)


def finished(env: ManagerBasedRlEnv) -> torch.Tensor:
  """solved, and the arm back at rest."""
  return solved(env) & (arm_to_rest(env) < HOME_RAD)


def too_fast(env: ManagerBasedRlEnv, limit: float) -> torch.Tensor:
  """A joint moving faster than `limit` rad/s: something broke, no command does that."""
  return (env.scene[ROBOT].data.joint_vel[:, :6].abs() > limit).any(dim=-1)


def cap_lost(env: ManagerBasedRlEnv, reach: float = 0.55) -> torch.Tensor:
  """The cap fell off the table, or out of the arm's reach."""
  c = cap_centre_w(env) - _origins(env)
  below = c[:, 2] < constants()["table_z"] - 0.02
  return below | (torch.linalg.norm(c[:, :2], dim=-1) > reach)
