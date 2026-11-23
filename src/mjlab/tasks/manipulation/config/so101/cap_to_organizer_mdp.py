"""Cap-to-organizer on the agent_101 digital twin: the MDP terms.

The instruction-following task the SmolVLA organizer models were collected and scored
on: one cap, closed side up, beside the clear 4x3 compartment organizer; put it into a
named compartment, go back to the rest pose and stay there. The teacher is told the
compartment as privileged state (its centre); one is drawn per episode, all 12 alike.

The arm, the cap, the action and the reach/grasp/lift/home stages are cap-to-mug's
(cap_to_mug_mdp, imported as c2m); this module swaps the mug for the organizer: its
layout (real2sim/live/layouts.py organizer), its success test (model.organizer_cell,
as sim-eval grades a compartment) and the carry/lower/release/clear stages toward a
compartment instead of the mug's opening.

Organizer frame (model.ORGANIZER): origin at the bottom centre, x along its length, +y
its front (toward the robot at yaw 0), z up. Row 0 is the front row, col 0 the +x end.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import torch

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.utils.lab_api.math import quat_apply, quat_inv

from . import cap_to_mug_mdp as c2m

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs import ManagerBasedRlEnv

ORG = "organizer"


@functools.cache
def org_constants() -> dict:
  """The organizer's numbers (model.ORGANIZER) and the layout sampler's (layouts ORG_*)."""
  t = twin.twin()
  o, lay = t.model.ORGANIZER, t.layouts
  return {
    "L": float(o["length"]),
    "D": float(o["depth"]),
    "H": float(o["height"]),
    "li": float(o["length"] - 2 * o["wall"]),
    "di": float(o["depth"] - 2 * o["wall"]),
    "floor": float(o["floor"]),
    "divider": float(o["divider"]),
    "rows": int(o["rows"]),
    "cols": int(o["cols"]),
    "lid_back": float(math.sqrt(max(o["lid_depth"] ** 2 - o["height"] ** 2, 0.0))),
    "pose": tuple(float(v) for v in lay.ORG_POSE),
    "dxy_yaw": (float(lay.ORG_DX), float(lay.ORG_DY), float(lay.ORG_DYAW)),
    "reach": float(lay.ORG_REACH),
    "rest_clear": float(lay.ORG_REST_CLEARANCE),
    "cap_clear": float(lay.ORG_CAP_CLEARANCE),
  }


def cell_centre_local(row: torch.Tensor, col: torch.Tensor) -> torch.Tensor:
  """(..., 2) a compartment's centre in the organizer frame (layouts.organizer's cells)."""
  o = org_constants()
  x = o["li"] / 2 - (col.float() + 0.5) * o["li"] / o["cols"]
  y = o["di"] / 2 - (row.float() + 0.5) * o["di"] / o["rows"]
  return torch.stack([x, y], dim=-1)


def cell_of(local: torch.Tensor) -> torch.Tensor:
  """(..., 2) long (row, col) of the compartment holding organizer-frame points (..., 3),
  -1 outside the cavity: model.organizer_cell, batched."""
  o = org_constants()
  x, y, z = local.unbind(-1)
  inside = (
    (x.abs() < o["li"] / 2)
    & (y.abs() < o["di"] / 2)
    & (z >= o["floor"] - 1e-4)
    & (z <= o["H"])
  )
  row = ((o["di"] / 2 - y) / (o["di"] / o["rows"])).floor().clamp(max=o["rows"] - 1)
  col = ((o["li"] / 2 - x) / (o["li"] / o["cols"])).floor().clamp(max=o["cols"] - 1)
  rc = torch.stack([row, col], dim=-1).long()
  return torch.where(inside[..., None], rc, torch.full_like(rc, -1))


def organizer_gap(
  xy: torch.Tensor, org_xy: torch.Tensor, yaw: torch.Tensor, lid: bool = True
) -> torch.Tensor:
  """layouts.organizer_gap, batched: table distance from xy (..., 2) to the organizer's
  footprint (0 inside), with or without the open lid behind it. yaw in rad."""
  o = org_constants()
  d = xy - org_xy
  c, s = torch.cos(yaw), torch.sin(yaw)
  lx = d[..., 0] * c + d[..., 1] * s
  ly = -d[..., 0] * s + d[..., 1] * c
  back = o["D"] / 2 + (o["lid_back"] if lid else 0.0)
  dx = (lx.abs() - o["L"] / 2).clamp(min=0.0)
  dy = torch.maximum(-back - ly, ly - o["D"] / 2).clamp(min=0.0)
  return torch.hypot(dx, dy)


# --- layouts (events) ----------------------------------------------------------------


def sample_layouts(n: int, device):
  """One organizer and one cap per env, as layouts.organizer draws them: the organizer
  within ORG_DX/DY/DYAW of ORG_POSE, its rim at x >= X_MIN and y >= -0.50, every
  compartment within ORG_REACH of the base, clear of the resting fingertips; the cap
  0.14-0.34 m out within 70 deg, ORG_CAP_CLEARANCE + its radius from the organizer and
  its lid, 7 cm from the resting fingertips. Returns org_xy, org_yaw (rad), cap_xy."""
  c, o = c2m.constants(), org_constants()
  tip = torch.as_tensor(c["rest_tip_xy"], dtype=torch.float32, device=device)
  k = 32
  (x0, y0, yaw0), (dx, dy, dyaw) = o["pose"], o["dxy_yaw"]
  org = torch.stack(
    [
      x0 + torch.empty(n, k, device=device).uniform_(-dx, dx),
      y0 + torch.empty(n, k, device=device).uniform_(-dy, dy),
    ],
    dim=-1,
  )
  yaw = torch.deg2rad(yaw0 + torch.empty(n, k, device=device).uniform_(-dyaw, dyaw))
  cs, sn = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]

  def to_base(
    loc: torch.Tensor,
  ) -> torch.Tensor:  # (m, 2) organizer frame -> (n, k, m, 2)
    x, y = loc[:, 0], loc[:, 1]
    return org[..., None, :] + torch.stack([x * cs - y * sn, x * sn + y * cs], dim=-1)

  sx = torch.tensor([-1.0, -1.0, 1.0, 1.0], device=device)
  sy = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device)
  corners = to_base(torch.stack([sx * o["L"] / 2, sy * o["D"] / 2], dim=-1))
  r, cc = torch.meshgrid(
    torch.arange(o["rows"], device=device),
    torch.arange(o["cols"], device=device),
    indexing="ij",
  )
  centres = to_base(cell_centre_local(r.flatten(), cc.flatten()))
  org_ok = (
    (corners[..., 0].amin(-1) >= c["x_min"])
    & (corners[..., 1].amin(-1) >= -0.50)
    & (torch.linalg.norm(centres, dim=-1).amax(-1) <= o["reach"])
    & (organizer_gap(tip, org, yaw, lid=False) >= o["rest_clear"])
  )
  org, ok_o = c2m._first_valid(org, org_ok)
  yaw, _ = c2m._first_valid(yaw[..., None], org_ok)
  yaw = yaw[:, 0]
  cap_c = c2m._polar(n, c["cap_r"], 128, device)
  cap_ok = (
    (cap_c[..., 0] >= c["x_min"])
    & (
      organizer_gap(cap_c, org[:, None], yaw[:, None])
      >= c["cap_d"] / 2 + o["cap_clear"]
    )
    & (torch.linalg.norm(cap_c - tip, dim=-1) >= c["rest_clear"])
  )
  cap, ok_c = c2m._first_valid(cap_c, cap_ok)
  if not bool((ok_o & ok_c).all()):  # vanishingly rare with 32 x 128 candidates
    bad = ~(ok_o & ok_c)
    org[bad] = torch.tensor([x0, y0], device=device)
    yaw[bad] = math.radians(yaw0)
    cap[bad] = torch.tensor([0.17, -0.20], device=device)
  return org, yaw, cap


def reset_layout(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
  """Place the organizer (yawed, on the table) and the cap closed side up beside it, and
  draw the episode's target compartment, uniform over all 12."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  n, dev, o = len(env_ids), env.device, org_constants()
  st = _state(env)
  org_xy, yaw, cap_xy = sample_layouts(n, dev)
  origin = c2m._origins(env)[env_ids]
  cap_state = torch.zeros(n, 13, device=dev)
  cap_state[:, :3] = origin + torch.cat([cap_xy, c2m._table_z(cap_xy)[:, None]], -1)
  cap_state[:, 3] = 1.0
  org_state = torch.zeros(n, 13, device=dev)
  org_state[:, :3] = origin + torch.cat([org_xy, c2m._table_z(org_xy)[:, None]], -1)
  org_state[:, 3] = torch.cos(yaw / 2)
  org_state[:, 6] = torch.sin(yaw / 2)
  env.scene[c2m.CAP].write_root_state_to_sim(cap_state, env_ids=env_ids)
  env.scene[ORG].write_root_state_to_sim(org_state, env_ids=env_ids)
  st["org_xy0"][env_ids] = org_xy
  cell = torch.randint(0, o["rows"] * o["cols"], (n,), device=dev)
  st["target"][env_ids] = torch.stack([cell // o["cols"], cell % o["cols"]], dim=-1)


def _state(env: ManagerBasedRlEnv) -> dict:
  st = getattr(env, "_cap_to_organizer", None)
  if st is None:
    st = {
      "org_xy0": torch.zeros(env.num_envs, 2, device=env.device),
      "target": torch.zeros(env.num_envs, 2, dtype=torch.long, device=env.device),
    }
    env._cap_to_organizer = st  # type: ignore[attr-defined]
  return st


def target_cell(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(B, 2) long: the episode's target (row, col)."""
  return _state(env)["target"]


# --- state helpers -------------------------------------------------------------------


def cap_in_org_local(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The cap centre in the organizer's frame."""
  org: Entity = env.scene[ORG]
  d = c2m.cap_centre_w(env) - org.data.root_link_pos_w
  return quat_apply(quat_inv(org.data.root_link_quat_w), d)


def target_w(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The target compartment's centre at rim height (world): the mug's rim centre here."""
  org: Entity = env.scene[ORG]
  t = target_cell(env)
  loc = torch.cat(
    [
      cell_centre_local(t[:, 0], t[:, 1]),
      torch.full((env.num_envs, 1), org_constants()["H"], device=env.device),
    ],
    dim=-1,
  )
  return org.data.root_link_pos_w + quat_apply(org.data.root_link_quat_w, loc)


def cap_cell(env: ManagerBasedRlEnv) -> torch.Tensor:
  return cell_of(cap_in_org_local(env))


def cap_in_target(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The cap centre in the target compartment, between its floor and the rim:
  model.organizer_cell == target, what the live twin reports as caps_cell."""
  return (cap_cell(env) == target_cell(env)).all(dim=-1)


def over_target(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The whole cap within the target compartment in xy (at any height above its floor)."""
  o, c = org_constants(), c2m.constants()
  t = target_cell(env)
  d = (cap_in_org_local(env)[:, :2] - cell_centre_local(t[:, 0], t[:, 1])).abs()
  half_x = (o["li"] / o["cols"] - o["divider"]) / 2 - c["cap_d"] / 2
  half_y = (o["di"] / o["rows"] - o["divider"]) / 2 - c["cap_d"] / 2
  return (d[:, 0] < half_x) & (d[:, 1] < half_y)


def metric_cap_in_target(env: ManagerBasedRlEnv) -> torch.Tensor:
  return cap_in_target(env).float()


def metric_cap_in_target_and_home(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (cap_in_target(env) & (c2m.arm_to_rest(env) < c2m.HOME_RAD)).float()


def metric_cap_in_wrong_cell(env: ManagerBasedRlEnv) -> torch.Tensor:
  cell = cap_cell(env)
  return ((cell[:, 0] >= 0) & ~cap_in_target(env)).float()


# --- observations ----------------------------------------------------------------------
# The same sizes and order as cap-to-mug's (rim -> target, handle -> organizer yaw), so
# its teacher's weights fit this observation as is.


def obs_target_from_ee(env: ManagerBasedRlEnv) -> torch.Tensor:
  return target_w(env) - c2m.ee_pos_w(env)


def obs_cap_from_target(env: ManagerBasedRlEnv) -> torch.Tensor:
  return c2m.cap_centre_w(env) - target_w(env)


def obs_org_yaw(env: ManagerBasedRlEnv) -> torch.Tensor:
  """The organizer's yaw as (cos, sin)."""
  q = env.scene[ORG].data.root_link_quat_w
  yaw = 2 * torch.atan2(q[:, 3], q[:, 0])
  return torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)


# --- rewards -------------------------------------------------------------------------
# Cap-to-mug's stages with "in the mug" -> "in the target compartment". Each is gated
# by the placement where its mug twin was, for the reasons given there.


def _not_placed(env: ManagerBasedRlEnv) -> torch.Tensor:
  return (~cap_in_target(env)).float()


def reward_reach(env: ManagerBasedRlEnv, std: float = 0.05) -> torch.Tensor:
  target = torch.tensor(c2m.GRASP_POINT, device=env.device)
  d = torch.linalg.norm(c2m.cap_in_gripper(env) - target, dim=-1)
  return (1 - torch.tanh(d / std)) * _not_placed(env)


def reward_close(env: ManagerBasedRlEnv) -> torch.Tensor:
  between = c2m.cap_between_fingers(env).float() * _not_placed(env)
  return between * (1 - c2m.jaw_open(env))


def reward_grasp(env: ManagerBasedRlEnv) -> torch.Tensor:
  held = c2m.fingers_on_cap(env).all(dim=-1) & c2m.cap_between_fingers(env)
  return held.float() * _not_placed(env)


def reward_lift(env: ManagerBasedRlEnv, clearance: float = 0.03) -> torch.Tensor:
  """Held and raised, up to the rim (5 cm) plus `clearance`."""
  target = org_constants()["H"] + clearance
  held = c2m.fingers_on_cap(env).all(dim=-1)
  frac = torch.clamp(c2m.lift_height(env) / target, 0.0, 1.0)
  return held.float() * frac * _not_placed(env)


# std 0.05, not the mug's 0.08: a compartment leaves the cap 8-11 mm each way, the mug's
# opening ~2 cm.
def reward_carry(env: ManagerBasedRlEnv, std: float = 0.05) -> torch.Tensor:
  """Over the rim and closing on the target compartment's centre."""
  cap_c, tgt = c2m.cap_centre_w(env), target_w(env)
  above = (cap_c[:, 2] - c2m.constants()["cap_h"] / 2) > tgt[:, 2] + 0.005
  d = torch.linalg.norm(cap_c[:, :2] - tgt[:, :2], dim=-1)
  return (above | over_target(env)).float() * (1 - torch.tanh(d / std))


def reward_lower(env: ManagerBasedRlEnv, std: float = 0.05) -> torch.Tensor:
  """Over the target compartment, bring the cap down to the rim; full once below it."""
  dz = cap_in_org_local(env)[:, 2] - org_constants()["H"]
  return over_target(env).float() * (1 - torch.tanh(dz.clamp(min=0.0) / std))


def reward_in_target(env: ManagerBasedRlEnv) -> torch.Tensor:
  return cap_in_target(env).float()


def reward_release(env: ManagerBasedRlEnv) -> torch.Tensor:
  free = ~c2m.fingers_on_cap(env).any(dim=-1)
  return cap_in_target(env).float() * torch.where(free, 1.0, c2m.jaw_open(env))


# No sideways way out as the mug has: the organizer is 22 x 15 cm, and leaving low over
# it drags it or knocks the cap out.
def reward_clear(env: ManagerBasedRlEnv, height: float = 0.06) -> torch.Tensor:
  """Once placed: the grasp site up out of the compartment, full at `height` above the
  rim (counted from the floor, so the climb out pays)."""
  H = org_constants()["H"]
  up = (c2m.ee_pos_w(env)[:, 2] - target_w(env)[:, 2] + H) / (height + H)
  return cap_in_target(env).float() * up.clamp(0.0, 1.0)


def reward_home(env: ManagerBasedRlEnv, std: float = 3.0) -> torch.Tensor:
  """Placed and clear: back to the rest pose, and still once there."""
  robot: Entity = env.scene[c2m.ROBOT]
  still = torch.exp(-torch.linalg.norm(robot.data.joint_vel[:, :5], dim=-1))
  d = c2m.arm_to_rest(env)
  near = 1 - torch.tanh(d / std)
  return reward_clear(env) * (near + (d < c2m.HOME_RAD).float() * still)


def penalty_org_moved(env: ManagerBasedRlEnv) -> torch.Tensor:
  """How far the organizer has been pushed from where it started (m)."""
  xy = env.scene[ORG].data.root_link_pos_w[:, :2] - c2m._origins(env)[:, :2]
  return torch.linalg.norm(xy - _state(env)["org_xy0"], dim=-1)


# --- terminations ---------------------------------------------------------------------


def org_tipped(env: ManagerBasedRlEnv, min_up: float = 0.8) -> torch.Tensor:
  """The organizer's up axis below `min_up` (sim-eval's 'organizer knocked over')."""
  q = env.scene[ORG].data.root_link_quat_w
  z = torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(q.shape[0], 3)
  return quat_apply(q, z)[:, 2] < min_up
