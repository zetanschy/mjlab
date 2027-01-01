"""Start states for the cap-to-mug task: moments all along it, not only from rest.

OmniReset (arXiv 2603.15789) replaces reward shaping by where episodes start: its four
families, built here from the twin's geometry alone, the way home after them, and the fast
port's own, moments of a script that does the task (metamorphysics/mmp_sgs_uwlab,
src/bridge.cu). No policy, no person's demonstration, and no action of the script is ever
shown to the learner:

  home      the cap in the mug, the arm just off it or on its way: only going home is left
  goal      the cap in the gripper, over the mug: 2 cm below the rim to 3 cm above it
  held      the cap in the gripper, just off the table to 25 cm up, half near the mug
  near      the cap on the table, the gripper around it, closed on it or open
  anywhere  the cap anywhere, beside the mug or under the arm; the arm anywhere or at rest
  scripted  the script's runs that succeed: over the cap, down, close, carry, let go

A state is proposed (PROPOSE), held still for SETTLE frames, and kept if it stays put
(check: omnireset/mdp/terminations.py check_reset_state_success, on MuJoCo's contacts).
scripts/so101_twin/make_starts.py fills a bank of them, UWLab's own StateBuffer.
start_from_bank then starts every training episode from one, picked by SGS (arXiv
2610.12465): more often the ones that end in success about half the time.

The cap and the mug go wherever the arm reaches in the front camera's view (CAP_R, MUG_R,
in_zone), wider than the task's own layouts: on the real arm a missed grasp or drop left the
cap beside the mug or under the arm, where no episode had started.

A state is a (STATE_DIM,) row, positions relative to the env's origin: everything a reset
has to put back. Velocities are 0.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.envs.mdp.actions import DifferentialIKActionCfg
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_mdp as m
from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis, quat_mul

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

FIELDS = {"joint_pos": 7, "target": 6, "cap": 7, "mug": 7}  # joint_pos: with Jaw_flex
STATE_DIM = sum(FIELDS.values())
SETTLE = 30  # frames (1 s) a proposal must survive

# Where starts put the cap and the mug: m from the base, where the arm's own reach ends at
# 0.41 to 0.43; rad from straight ahead; and the x and y (m) that the front camera sees.
CAP_R, MUG_R, AHEAD = (0.08, 0.42), (0.12, 0.42), math.radians(110.0)
VIEW = ((-0.30, 0.35), (-0.44, 0.0))
APART = 0.04  # between their centres, at least: about touching

# How far the cap may move while a proposal settles (m): OmniReset's limits.
CAP_MOVES = {
  "home": 0.025,
  "goal": 0.025,
  "held": 0.05,
  "near": 0.01,
  "anywhere": 0.01,
  "scripted": 0.05,
}
MUG_MOVES = 0.005
GRASP_TIP_Z = -0.1038  # the fingertips in the gripper frame (real2sim/kinematics.py)
# The deepest contact allowed between two things (m), None = they may not touch.
DEEPEST = {
  ("arm", "mug"): None,
  ("arm", "table"): -0.001,
  ("arm", "cap"): -0.003,
  ("cap", "mug"): -0.001,
}


@functools.cache
def uwlab(name: str):
  """nist/utils/<name>.py of the papers' code, agent_101's thirdparty/uwlab. By path: the
  file needs only torch, but its package imports Isaac Lab."""
  root = twin.AGENT101 / "thirdparty/uwlab/source/uwlab_tasks/uwlab_tasks"
  path = root / f"manager_based/manipulation/nist/utils/{name}.py"
  spec = importlib.util.spec_from_file_location(f"uwlab_{name}", path)
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


# --- a state, to and from the sim ------------------------------------------------------


def split(states: torch.Tensor) -> dict[str, torch.Tensor]:
  return dict(zip(FIELDS, states.split(list(FIELDS.values()), dim=-1), strict=True))


def _action(env: ManagerBasedRlEnv) -> m.IntegratedJointPositionAction:
  term = env.action_manager.get_term("joint_pos")
  assert isinstance(term, m.IntegratedJointPositionAction)
  return term


def read_states(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(num_envs, STATE_DIM): every env as it is now."""
  o = env.scene.env_origins
  pose = []
  for name in (m.CAP, m.MUG):
    d = env.scene[name].data
    pose += [d.root_link_pos_w - o, d.root_link_quat_w]
  q = env.scene[m.ROBOT].data.joint_pos
  return torch.cat([q, _action(env).target, *pose], dim=-1)


def write_states(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, states: torch.Tensor
) -> None:
  """Put env_ids in these states. The servos' targets land at the action term's next
  reset, which env.reset runs right after its reset events."""
  s = split(states)
  env.scene[m.ROBOT].write_joint_state_to_sim(
    s["joint_pos"], torch.zeros_like(s["joint_pos"]), env_ids=env_ids
  )
  for name, pose in ((m.CAP, s["cap"]), (m.MUG, s["mug"])):
    root = torch.cat([pose, torch.zeros_like(pose[:, :6])], dim=-1)
    root[:, :3] += env.scene.env_origins[env_ids]
    env.scene[name].write_root_state_to_sim(root, env_ids=env_ids)
  _action(env).start[env_ids] = s["target"]
  m._state(env)["mug_xy0"][env_ids] = s["mug"][:, :2]


def _axes(states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """(N, 2, 3) each: where the cap and the mug are, and where their axes point."""
  s = split(states)
  pose = torch.stack([s["cap"], s["mug"]], dim=1)
  z = pose.new_tensor((0.0, 0.0, 1.0)).expand(len(pose), 2, 3)
  return pose[..., :3], quat_apply(pose[..., 3:], z)


def hold(env: ManagerBasedRlEnv, states: torch.Tensor, frames: int) -> torch.Tensor:
  """Put every env in its state and command nothing; (num_envs,) for how many of the last
  frames in a row nothing moved, at check_reset_state_success' speeds. From the poses, not
  the sim's velocities: a cap at rest reads ~1 rad/s of solver jitter and tilts 0 deg."""
  ids = torch.arange(env.num_envs, device=env.device)
  write_states(env, ids, states)
  env.action_manager.reset(ids)
  still = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
  zero = torch.zeros(env.num_envs, 6, device=env.device)
  was = _axes(states)
  for _ in range(frames):
    env.step(zero)
    now = _axes(read_states(env))
    speed, turn = (
      (b - a).norm(dim=-1).amax(-1) / env.step_dt for a, b in zip(was, now, strict=True)
    )
    arm = env.scene[m.ROBOT].data.joint_vel.abs().sum(-1)
    ok = (speed < 0.1) & (turn < 1.0) & (arm < 5.0)
    still, was = torch.where(ok, still + 1, 0), now
  return still


# --- what makes a proposal a valid start --------------------------------------------------


def deepest_contacts(env: ManagerBasedRlEnv) -> dict[tuple[str, str], torch.Tensor]:
  """(num_envs,) per pair of DEEPEST: its deepest contact (m, negative = overlap; inf =
  they do not touch)."""
  mj, c = env.sim.mj_model, env.sim.data.contact
  kinds = ("arm", "table", "cap", "mug")
  of = {f"{m.CAP}/{m.CAP}": 2, f"{m.MUG}/{m.MUG}": 3, f"{m.ROBOT}/mocap_base": 1}
  kind = torch.tensor(
    [of.get(mj.body(b).name, 0) for b in mj.geom_bodyid], device=env.device
  )
  n = int(env.sim.data.nacon[0])
  world, dist = c.worldid[:n].long(), c.dist[:n]
  pair = kind[c.geom[:n].long()].sort(dim=-1).values
  out = {}
  for a, b in DEEPEST:
    i, j = sorted((kinds.index(a), kinds.index(b)))
    hit = (pair[:, 0] == i) & (pair[:, 1] == j) & (dist < 0)
    out[a, b] = torch.full((env.num_envs,), math.inf, device=env.device).scatter_reduce(
      0, world[hit], dist[hit], "amin"
    )
  return out


def check(
  env: ManagerBasedRlEnv, family: str, proposed: torch.Tensor, still: torch.Tensor
) -> dict[str, torch.Tensor]:
  """The conditions a proposal of `family` must all meet once held, by name."""
  want, now = split(proposed), split(read_states(env))
  moved = {k: (now[k][:, :3] - want[k][:, :3]).norm(dim=-1) for k in ("cap", "mug")}
  fingers = m.fingers_on_cap(env)
  out = {
    "still": still >= 5,
    "cap stayed": moved["cap"] < CAP_MOVES[family],
    "mug stayed": moved["mug"] < MUG_MOVES,
    "camera clear": m.metric_grip_cam_low(env) == 0,
    "not yet solved": ~m.finished(env) if family == "home" else ~m.solved(env),
  }
  if family == "home":
    out["in the mug"] = m.solved(env)
  if family in ("goal", "held"):
    out["held"] = fingers.all(-1)
  for pair, depth in deepest_contacts(env).items():
    limit = DEEPEST[pair]
    out[" ".join(pair)] = depth.isinf() if limit is None else depth > limit
  return out


# --- proposals ---------------------------------------------------------------------------


def _uniform(n: int, lo: float, hi: float, device) -> torch.Tensor:
  return lo + (hi - lo) * torch.rand(n, device=device)


def _disc(n: int, radius: float, device) -> torch.Tensor:
  r = radius * torch.rand(n, device=device).sqrt()
  a = _uniform(n, -math.pi, math.pi, device)
  return torch.stack([r * a.cos(), r * a.sin()], dim=-1)


def _turn(angle: torch.Tensor, axis: tuple[float, float, float]) -> torch.Tensor:
  return quat_from_angle_axis(angle, angle.new_tensor(axis).expand(len(angle), 3))


def _cap_quat(n: int, device) -> torch.Tensor:
  """Either side up, turned any way."""
  q = _turn(_uniform(n, -math.pi, math.pi, device), (0.0, 0.0, 1.0))
  flipped = quat_mul(q, q.new_tensor(m.FLIP_X).expand(n, 4))
  return torch.where(torch.rand(n, 1, device=device) < 0.5, flipped, q)


def _cap_pose(centre: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
  z = centre.new_tensor((0.0, 0.0, 1.0)).expand_as(centre)
  return torch.cat(
    [centre - quat_apply(quat, z) * m.constants()["cap_h"] / 2, quat], -1
  )


def _on_table(xy: torch.Tensor, height: float) -> torch.Tensor:
  return torch.cat([xy, m._table_z(xy)[:, None] + height], dim=-1)


def _mug_pose(xy: torch.Tensor) -> torch.Tensor:
  up = xy.new_tensor((1.0, 0.0, 0.0, 0.0)).expand(len(xy), 4)
  return torch.cat([_on_table(xy, 0.0), up], dim=-1)


def in_zone(xy: torch.Tensor, r_range: tuple[float, float]) -> torch.Tensor:
  """Where a start may put things: that far out, not behind the arm, in camera view."""
  x, y, r = xy[..., 0], xy[..., 1], xy.norm(dim=-1)
  seen = (x >= VIEW[0][0]) & (x <= VIEW[0][1]) & (y >= VIEW[1][0]) & (y <= VIEW[1][1])
  return (
    (r >= r_range[0]) & (r <= r_range[1]) & (torch.atan2(x, -y).abs() <= AHEAD) & seen
  )


def _spot(n: int, r_range: tuple[float, float], device) -> torch.Tensor:
  """A place in the zone for each env, distance and direction uniform."""
  r = torch.empty(n, 32, device=device).uniform_(*r_range)
  a = torch.empty(n, 32, device=device).uniform_(-AHEAD, AHEAD)
  places = torch.stack([r * a.sin(), -r * a.cos()], dim=-1)
  return m._first_valid(places, in_zone(places, r_range))[0]


def _beside(xy: torch.Tensor, lo: float = APART, hi: float = 0.10) -> torch.Tensor:
  """A place from lo to hi (m) away from each, every distance as likely."""
  n, dev = len(xy), xy.device
  r, a = _uniform(n, lo, hi, dev), _uniform(n, -math.pi, math.pi, dev)
  return xy + torch.stack([r * a.cos(), r * a.sin()], dim=-1)


@functools.cache
def _jaw(gap: float) -> float:
  """The jaw angle (rad) that leaves this gap between the fingers (m)."""
  return float(
    importlib.import_module("real2sim.kinematics").default().jaw_rad_for_gap(gap)
  )


def arm_poses(
  env: ManagerBasedRlEnv,
  jaw: torch.Tensor,
  grasp: torch.Tensor,
  lift: torch.Tensor,
  r_range: tuple[float, float],
  tries: int = 40,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Random arm poses that hold the gripper-frame point `grasp` `lift` metres above where a
  cap's centre rests on the table: (joints, that point, the gripper's quat, found).

  Joints are drawn over their whole range (the wrist roll over the action's), then the
  shoulder pitch is solved for the height: 5 joints have no inverse kinematics for a pose.
  Kept within r_range and with the gripper within 60 deg of straight down, as OmniReset."""
  robot: Entity = env.scene[m.ROBOT]
  act, n, dev = _action(env), env.num_envs, env.device
  body, pitch = robot.find_bodies("gripper")[0][0], robot.joint_names.index("Pitch")
  lo, hi = act._lo[:, :5], act._hi[:, :5]
  rest = m.constants()["cap_h"] / 2

  def reach(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    env.sim.forward()
    quat = robot.data.body_link_quat_w[:, body]
    pos = robot.data.body_link_pos_w[:, body] - env.scene.env_origins
    p = pos + quat_apply(quat, grasp)
    return p, quat, p[:, 2] - m._table_z(p[:, :2]) - rest - lift

  best_q = robot.data.default_joint_pos.clone()
  best_p, best_quat = torch.zeros(n, 3, device=dev), torch.zeros(n, 4, device=dev)
  found = torch.zeros(n, dtype=torch.bool, device=dev)
  down = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
  for _ in range(tries):
    q = torch.zeros_like(best_q)
    q[:, :5], q[:, 5] = lo + (hi - lo) * torch.rand_like(lo), jaw
    for _ in range(4):  # Newton on the shoulder pitch, its slope by finite difference
      err, step = reach(q)[2], torch.zeros_like(q)
      step[:, pitch] = 1e-2
      slope = (reach(q + step)[2] - err) / 1e-2
      slope = torch.where(slope.abs() < 0.02, 0.02, slope)
      q[:, pitch] -= (err / slope).clamp(-0.5, 0.5)
    p, quat, err = reach(q)
    ok = (err.abs() < 1e-3) & (quat_apply(quat, down)[:, 2] > 0.5) & ~found
    ok &= ((q[:, :5] >= lo) & (q[:, :5] <= hi)).all(-1) & in_zone(p[:, :2], r_range)
    best_q[ok], best_p[ok], best_quat[ok] = q[ok], p[ok], quat[ok]
    found |= ok
    if found.all():
      break
  return best_q, best_p, best_quat, found


@functools.cache
def _grasp_x() -> float:
  """Where the closing fingers centre a cap, across the gripper frame (m): grasp_centre,
  on the finger meshes, at a pose with the gripper straight down."""
  c, k = m.constants(), importlib.import_module("real2sim.kinematics").default()
  centre = importlib.import_module("real2sim.isaac.placement").grasp_centre
  q = [0.0, 0.0, 0.0, math.pi / 2, 0.0, _jaw(c["cap_d"])]
  T = k.link_T(q, "gripper")
  z = T[2, 3] - 0.09
  xy = centre(k, q, c["cap_d"], z - c["cap_h"] / 2, z + c["cap_h"] / 2)["xy"]
  return float(T[:3, 0] @ ([*xy, z] - T[:3, 3]))


def _grasp(env: ManagerBasedRlEnv, up: float) -> torch.Tensor:
  """The cap's centre in the gripper frame when a grasp holds it: level with the fingertips
  or up to `up` metres further in, and up to 6 mm off the pads' middle."""
  n, dev = env.num_envs, env.device
  tip = GRASP_TIP_Z + m.constants()["cap_h"] / 2
  x = torch.full((n,), _grasp_x(), device=dev)
  return torch.stack(
    [x, _uniform(n, -0.006, 0.006, dev), _uniform(n, tip, tip + up, dev)], dim=-1
  )


def _in_hand(
  env: ManagerBasedRlEnv, lift: torch.Tensor, r_range: tuple[float, float]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """The cap between the fingers, `lift` above the table: (joints + target + cap pose, the
  cap's centre, found). The jaw starts at the cap and is told to close further."""
  n, dev = env.num_envs, env.device
  jaw = torch.full((n,), _jaw(m.constants()["cap_d"] + 3e-4), device=dev)
  grasp = _grasp(env, 0.017)
  q, p, quat, found = arm_poses(env, jaw, grasp, lift, r_range)
  # The flat finger pads let the cap lean one way only: about the axis they close along.
  lean = _turn(_uniform(n, -0.6, 0.6, dev), (1.0, 0.0, 0.0))
  cap = _cap_pose(p, quat_mul(quat, quat_mul(lean, _cap_quat(n, dev))))
  target = q[:, :6].clone()
  target[:, 5] = _uniform(n, float(_action(env)._lo[0, 5]), 0.0, dev)
  return torch.cat([q, target, cap], dim=-1), p, found


def propose_home(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """The cap lies in the mug. The hand is open in 1 of 2, from just inside the rim, where it
  let go, to 10 cm over it; else the arm is on its way, any part of the line from any pose to
  rest. With poses drawn anywhere instead, none was within 0.6 rad of rest and no episode
  ever ended there."""
  c, n, dev = m.constants(), env.num_envs, env.device
  over = torch.rand(n, device=dev) < 0.5
  rim = c["mug_h"] - c["cap_h"] / 2 + _uniform(n, -0.02, 0.10, dev)
  lift = torch.where(over, rim, _uniform(n, 0.0, 0.30, dev))
  jaw = _uniform(n, _jaw(c["cap_d"] + 0.006), _jaw(0.07), dev)
  q, p, _, found = arm_poses(env, jaw, _grasp(env, 0.0), lift, MUG_R)
  rest = env.scene[m.ROBOT].data.default_joint_pos
  q = rest + torch.where(over, 1.0, _uniform(n, 0.0, 1.0, dev))[:, None] * (q - rest)
  xy = torch.where(over[:, None], p[:, :2] + _disc(n, 0.025, dev), _spot(n, MUG_R, dev))
  floor = twin.mug_dims()["floor"] + 0.001
  centre = _on_table(xy + _disc(n, 0.004, dev), floor + c["cap_h"] / 2)
  cap = _cap_pose(centre, _cap_quat(n, dev))
  return torch.cat([q, q[:, :6], cap, _mug_pose(xy)], -1), found & in_zone(xy, MUG_R)


def propose_goal(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  c, n, dev = m.constants(), env.num_envs, env.device
  over = _uniform(n, -0.02, 0.03, dev)  # of the cap's centre, over the rim
  lift = c["mug_h"] - c["cap_h"] / 2 + over
  hand, p, found = _in_hand(env, lift, MUG_R)
  xy = p[:, :2] + _disc(n, 0.025, dev)  # a cap let go that far off still lands inside
  return torch.cat([hand, _mug_pose(xy)], -1), found & in_zone(xy, MUG_R)


def propose_held(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  n, dev = env.num_envs, env.device
  hand, p, found = _in_hand(env, _uniform(n, 0.0, 0.25, dev), CAP_R)
  # With the mug anywhere, 4% were within 7 cm of it: a policy learned from `goal` to let
  # go at once wherever it was, and nothing taught it to carry the cap over first.
  close = torch.rand(n, 1, device=dev) < 0.5
  mug = torch.where(close, _beside(p[:, :2], 0.0, 0.15), _spot(n, MUG_R, dev))
  return torch.cat([hand, _mug_pose(mug)], -1), found & in_zone(mug, MUG_R)


def propose_near(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """A quarter closed on the cap where it lies, the rest open: from around it to 12 cm above
  and 6 cm beside, no distance rarer than the others. Drawn evenly over that volume, 5% were
  within 1.5 cm, the only ones a policy solved, and it did not learn to pick up from there.
  Spread as the fast port's scripted demonstration spreads its states; OmniReset stays within
  2 cm of the grasp, closing. The far end leads on to `anywhere`. In 1 of 3 the mug stands
  beside the cap."""
  c, n, dev = m.constants(), env.num_envs, env.device
  shut = torch.rand(n, device=dev) < 0.25
  far = _uniform(n, 0.0, 1.0, dev)
  wide = _uniform(n, _jaw(c["cap_d"] + 0.006), _jaw(0.07), dev)
  jaw = torch.where(shut, _jaw(c["cap_d"] + 3e-4), wide)
  lift = torch.where(shut, 0.0, far * _uniform(n, 0.0, 0.12, dev))
  q, p, _, found = arm_poses(env, jaw, _grasp(env, 0.0), lift, CAP_R)
  xy = p[:, :2] + torch.where(shut, 0.0, far)[:, None] * _disc(n, 0.06, dev)
  close = torch.rand(n, 1, device=dev) < 1 / 3
  mug = torch.where(close, _beside(xy), _spot(n, MUG_R, dev))
  target = q[:, :6].clone()
  target[shut, 5] = _uniform(n, float(_action(env)._lo[0, 5]), 0.0, dev)[shut]
  cap = _cap_pose(_on_table(xy, c["cap_h"] / 2), _cap_quat(n, dev))
  ok = found & in_zone(xy, CAP_R) & in_zone(mug, MUG_R)
  ok &= (mug - xy).norm(dim=-1) >= APART
  return torch.cat([q, target, cap, _mug_pose(mug)], -1), ok


def propose_anywhere(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """The cap anywhere in 1 of 2, beside the mug in 1 of 4 and under the arm in 1 of 4; the
  arm at rest in 1 of 4, as every real episode starts."""
  c, n, dev = m.constants(), env.num_envs, env.device
  jaw = _uniform(n, *_action_range(env, 5), dev)
  lift = _uniform(n, 0.0, 0.30, dev)
  q, p, _, found = arm_poses(env, jaw, _grasp(env, 0.0), lift, CAP_R)
  rest = torch.rand(n, device=dev) < 0.25
  q[rest] = env.scene[m.ROBOT].data.default_joint_pos[rest]
  mug, which = _spot(n, MUG_R, dev), torch.rand(n, 1, device=dev)
  # Under the arm: on the line from its base to the hand.
  under = p[:, :2] * _uniform(n, 0.3, 1.0, dev)[:, None] + _disc(n, 0.02, dev)
  xy = torch.where(which < 0.5, _spot(n, CAP_R, dev), under)
  xy = torch.where(which > 0.75, _beside(mug), xy)
  ok = (found | rest) & in_zone(xy, CAP_R) & ((mug - xy).norm(dim=-1) >= APART)
  cap = _cap_pose(_on_table(xy, c["cap_h"] / 2), _cap_quat(n, dev))
  return torch.cat([q, q[:, :6], cap, _mug_pose(mug)], -1), ok


def _action_range(env: ManagerBasedRlEnv, joint: int) -> tuple[float, float]:
  act = _action(env)
  return float(act._lo[0, joint]), float(act._hi[0, joint])


OVER, DOWN, CLOSE, CARRY, LET_GO = range(5)  # the script's phases
GOING_DOWN, CLOSING, SCRIPT = 36, 12, 300  # frames: at most, exactly, a whole run


def play_script(
  env: ManagerBasedRlEnv,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Do the task by script in every env, from anywhere: (SCRIPT, num_envs, ...) states and
  phases, and (num_envs,) the frame each was solved at, SCRIPT if it never was.

  mjlab's differential IK moves the point a grasp holds, over the cap, down to it, up and
  over the mug, leaning to the arm pose drawn for the grasp: 5 joints cannot hold a gripper
  orientation. A cap that is not in hand while carrying is fetched again."""
  c, n, dev = m.constants(), env.num_envs, env.device
  act, robot = _action(env), env.scene[m.ROBOT]
  shut, wide = _jaw(c["cap_d"] + 3e-4), _jaw(0.06)
  grasp = _grasp(env, 0.0)
  zero = torch.zeros(n, device=dev)
  posture, p, _, found = arm_poses(env, zero + shut, grasp, zero, CAP_R)
  start, free = propose_anywhere(env)
  parts = split(start)
  cap = _cap_pose(_on_table(p[:, :2], c["cap_h"] / 2), _cap_quat(n, dev))
  clear = (parts["mug"][:, :2] - p[:, :2]).norm(dim=-1) >= c["cap_mug"]
  hold(env, torch.cat([parts["joint_pos"], parts["target"], cap, parts["mug"]], -1), 1)

  ik = DifferentialIKActionCfg(
    entity_name=m.ROBOT,
    actuator_names=tuple(act._target_names[:5]),
    frame_name="gripper",
    use_relative_mode=False,
    orientation_weight=0.0,
    posture_weight=0.02,
  ).build(env)
  ik._posture_target = posture[:, :5]
  body = robot.find_bodies("gripper")[0][0]
  up = torch.tensor([0.0, 0.0, 1.0], device=dev)
  over_rim = c["mug_h"] + c["cap_h"] / 2 + 0.025
  phase, since = torch.zeros(2, n, dtype=torch.long, device=dev)
  solved_at = torch.full((n,), SCRIPT, device=dev)
  states, phases = [], []
  for t in range(SCRIPT):
    states.append(read_states(env))
    phases.append(phase)
    solved_at = torch.where(m.solved(env) & (solved_at == SCRIPT), t, solved_at)
    quat = robot.data.body_link_quat_w[:, body]
    offset = quat_apply(quat, grasp)
    point = robot.data.body_link_pos_w[:, body] + offset
    centre = m.cap_centre_w(env)
    mug = env.scene[m.MUG].data.root_link_pos_w + over_rim * up
    above = centre + 0.05 * up * (phase == OVER)[:, None]
    goal = torch.where((phase <= CLOSE)[:, None], above, mug)
    # Up first, then across, over the cup's rim: a straight line knocks it over.
    far = (goal - point)[:, :2].norm(dim=-1) > 0.04
    goal[far, 2] = mug[far, 2]
    low = far & (point[:, 2] < mug[:, 2] - 0.02)
    goal[low, :2] = point[low, :2]
    ik.process_actions(goal - offset)
    step = torch.zeros(n, 6, device=dev)
    step[:, :5] = 0.3 * ik.compute_dq()
    step[phase == CLOSE, :5] = 0.0
    gripped = (phase == CLOSE) | (phase == CARRY)
    step[:, 5] = torch.where(gripped, act._lo[:, 5], wide) - act.target[:, 5]
    env.step(step / act._scale)

    off = (goal - point).norm(dim=-1)
    lost = (phase == CARRY) & ((centre - point).norm(dim=-1) > 0.025)
    done = torch.stack(
      [
        (off < 0.008) & ~far,
        (off < 0.004) | (since >= GOING_DOWN),
        since >= CLOSING,
        (off < 0.008) & ~far,
        zero > 0,
      ]
    )[phase, torch.arange(n, device=dev)]
    was = phase
    phase = torch.where(lost, OVER, phase + done.long())
    since = torch.where(phase == was, since + 1, 0)
  solved_at[~(found & free & clear)] = SCRIPT
  return torch.stack(states), torch.stack(phases), solved_at


def propose_scripted(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
  """Moments of the runs that succeed, every phase as likely: a policy learns them from the
  last to the first, and none may be thin (the fast port's rule)."""
  states, phases, solved_at = play_script(env)
  t = torch.arange(len(states), device=env.device)[:, None]
  mine = torch.nn.functional.one_hot(phases, LET_GO + 1) * (t < solved_at)[..., None]
  share = (mine / mine.sum(dim=0).clamp(min=1)).sum(dim=-1)  # of each moment, per env
  won = (solved_at < len(states)).nonzero().flatten()  # a third or so of the runs
  runs = won[torch.randint(len(won), (env.num_envs,), device=env.device)]
  pick = torch.multinomial(share.T[runs], 1)[:, 0]
  return states[pick, runs], torch.ones_like(runs, dtype=torch.bool)


PROPOSE: dict[str, Callable[[ManagerBasedRlEnv], tuple[torch.Tensor, torch.Tensor]]] = {
  "home": propose_home,
  "goal": propose_goal,
  "held": propose_held,
  "near": propose_near,
  "anywhere": propose_anywhere,
  "scripted": propose_scripted,
}


def settled(
  env: ManagerBasedRlEnv, family: str
) -> tuple[torch.Tensor, dict[str, float]]:
  """One batch of `family`: the states that passed, as they are after settling, and the
  share of the batch that met each condition."""
  proposed, found = PROPOSE[family](env)
  conditions = check(env, family, proposed, hold(env, proposed, SETTLE))
  conditions["found"] = found
  ok = torch.stack(list(conditions.values())).all(dim=0)
  return read_states(env)[ok], {
    k: float(v.float().mean()) for k, v in conditions.items()
  }


# --- the bank, and which of its states an episode starts from -------------------------------


def twin_id() -> str:
  """Changes with anything a start state was computed from: the scene, servos or mug."""
  return f"{twin.scene().hash}-{twin.twin().objects.dims_hash(twin.mug_dims())}"


def load_bank(path: Path, device):
  """make_starts.py's bank, refused if the twin has changed since."""
  if not path.is_file():
    raise FileNotFoundError(
      f"no start states at {path}: scripts/so101_twin/make_starts.py"
    )
  made_for = json.loads(path.with_suffix(".json").read_text())["twin"]
  if made_for != twin_id():
    raise ValueError(f"{path} was made for another twin ({made_for}, now {twin_id()})")
  size = torch.load(path, map_location="cpu")["size"]
  bank = uwlab("state_buffer").StateBuffer(size, STATE_DIM, device)
  bank.load(str(path))
  return bank


def beta_sampling_probs(
  success_rates: torch.Tensor,
  target: float = 0.5,
  kappa: float = 1.0,
  temperature: float = 2.0,
  eps: float = 1e-8,
) -> torch.Tensor:
  """How often to start from each state: a Beta kernel on its success rate, peaked at
  `target`. kappa narrows the peak, temperature flattens it. UWLab's, unchanged:
  nist/mdp/events.py, Copyright (c) 2022-2026 The Isaac Lab Project Developers and
  2024-2026 The UW Lab Project Developers, BSD-3-Clause; that file needs Isaac Lab."""
  t = max(0.0, min(1.0, target))
  k = max(0.0, kappa)
  a = 1.0 + k * t
  b = 1.0 + k * (1.0 - t)
  w = (success_rates + eps).pow(a - 1.0) * (1.0 - success_rates + eps).pow(b - 1.0)
  w = w.clamp_min(eps)
  return torch.softmax(torch.log(w + eps) / max(1.0, temperature), dim=0)


def part_done(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Success for a run's first stage: a `home` start ends at home, any other as soon as the
  cap is in the mug. With the whole task asked of all, the way home was learned first, and
  by then the jaw opened at once in every state (+5, the limit is 2): 300 updates later
  holding the cap still won 1.5%."""
  starts = env.event_manager.get_term_cfg("start").func
  home = starts.bank.tags == starts.bank.tag_names.index("home")
  return torch.where(home[starts.slots], m.finished(env), m.solved(env))


class start_from_bank:
  """Reset event: note how the episode that ends did, then start the next one from a bank
  state. UWLab's reset_accumulator, with the bank made beforehand and a `uniform` share,
  so that no state is forgotten. `memory`: the episodes a state's success rate is over.

  shortcut: a resumed run starts its success rates over; save monitor.state_dict() with
  the checkpoints if relearning them costs more than some tens of updates."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    self.bank = load_bank(Path(cfg.params["bank"]), env.device)
    n = len(self.bank)
    self.success_rate = torch.full((n,), 0.5, device=env.device)
    self.monitor = uwlab("success_monitor").SuccessMonitor(
      n, cfg.params["memory"], env.device, self.success_rate
    )
    self.slots = torch.full((env.num_envs,), -1, device=env.device)
    tags = torch.nn.functional.one_hot(self.bank.tags, len(self.bank.tag_names))
    self.member = tags.float()  # (states, families)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    bank: str,
    memory: int,
    kappa: float,
    temperature: float,
    uniform: float,
  ) -> None:
    del bank, memory  # used by __init__
    if env_ids is None:
      env_ids = torch.arange(env.num_envs, device=env.device)
    slots = self.slots[env_ids]
    ran = slots >= 0
    if ran.any():
      won = env.termination_manager.get_term("success")[env_ids].float()
      self.monitor.success_update(slots[ran], won[ran])
    probs = beta_sampling_probs(
      self.success_rate, kappa=kappa, temperature=temperature, eps=1e-4
    )
    probs = (1 - uniform) * probs + uniform / len(probs)
    slots = torch.multinomial(probs, len(env_ids), replacement=True)
    self.slots[env_ids] = slots
    write_states(env, env_ids, self.bank.sample(slots))
    rate = self.success_rate @ self.member / self.member.sum(dim=0)
    share = probs @ self.member
    log = env.extras.setdefault("log", {})
    for i, family in enumerate(self.bank.tag_names):
      log[f"SGS/success_rate/{family}"] = rate[i]
      log[f"SGS/share/{family}"] = share[i]
