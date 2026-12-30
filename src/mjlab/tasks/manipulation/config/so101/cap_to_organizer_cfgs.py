"""Cap-to-organizer on the agent_101 digital twin: env and PPO configs.

Mjlab-CapToOrganizer-So101-Twin is a STATE TEACHER like Mjlab-CapToMug-So101-Twin,
whose physics, action (integrated targets, servo dead time and slew, Wrist_Roll range),
finger contact sensors and PPO it keeps. What changes: the clear 4x3 organizer in
place of the mug, the cap always closed side up (the twin's organizer layout), and a
target compartment per episode that the teacher observes.

Rewards, in stages: reach the cap, close the jaw there, both fingers on it, lift it
over the 5 cm rim, carry it over the target compartment, lower it in, have it inside
(model.organizer_cell == target), let go, climb out, then return to the rest pose and
stay still. Penalties: action rate, joint limits, pushing the organizer.
Episodes end on time (20 s), a tipped organizer or a lost cap.
"""

from __future__ import annotations

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp

from . import cap_to_mug_mdp as c2m
from . import cap_to_organizer_mdp as c2o
from .cap_to_mug_cfgs import (
  _state_terms,
  so101_cap_to_mug_env_cfg,
  so101_cap_to_mug_ppo_runner_cfg,
)


def _org_terms(noise: bool) -> dict[str, ObservationTermCfg]:
  """Cap-to-mug's terms, same order and sizes, the mug's swapped for the organizer's."""
  terms = _state_terms(noise)
  swap = {
    "rim_from_ee": ("target_from_ee", c2o.obs_target_from_ee),
    "cap_from_rim": ("cap_from_target", c2o.obs_cap_from_target),
    "handle": ("org_yaw", c2o.obs_org_yaw),
  }
  out = {}
  for k, term in terms.items():
    if k in swap:
      k, term.func = swap[k]
    out[k] = term
  return out


def so101_cap_to_organizer_env_cfg(
  play: bool = False, num_envs: int = 4096
) -> ManagerBasedRlEnvCfg:
  cfg = so101_cap_to_mug_env_cfg(play=play, num_envs=num_envs)
  cfg.scene = twin.scene_cfg(
    num_envs=num_envs,
    substeps=twin.RL_SUBSTEPS,
    n_caps=1,
    joint_pos=c2m.rest_joint_pos(),
    sensors=cfg.scene.sensors,
    organizer=True,
  )
  cfg.observations = {
    "actor": ObservationGroupCfg(_org_terms(noise=True), enable_corruption=not play),
    "critic": ObservationGroupCfg(_org_terms(noise=False), enable_corruption=False),
  }
  cfg.events["reset_layout"] = EventTermCfg(func=c2o.reset_layout, mode="reset")
  joints = tuple(twin.twin().units.URDF_JOINTS)
  cfg.rewards = {
    "reach": RewardTermCfg(func=c2o.reward_reach, weight=1.0),
    "close": RewardTermCfg(func=c2o.reward_close, weight=0.5),
    "grasp": RewardTermCfg(func=c2o.reward_grasp, weight=2.0),
    "lift": RewardTermCfg(func=c2o.reward_lift, weight=6.0),
    "carry": RewardTermCfg(func=c2o.reward_carry, weight=4.0),
    "lower": RewardTermCfg(func=c2o.reward_lower, weight=4.0),
    "in_target": RewardTermCfg(func=c2o.reward_in_target, weight=10.0),
    "release": RewardTermCfg(func=c2o.reward_release, weight=5.0),
    "clear": RewardTermCfg(func=c2o.reward_clear, weight=2.0),
    "home": RewardTermCfg(func=c2o.reward_home, weight=10.0),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    "joint_limits": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-1.0,
      params={"asset_cfg": SceneEntityCfg(c2m.ROBOT, joint_names=joints)},
    ),
    "org_moved": RewardTermCfg(func=c2o.penalty_org_moved, weight=-2.0),
  }
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "org_tipped": TerminationTermCfg(func=c2o.org_tipped),
    "cap_lost": TerminationTermCfg(func=c2m.cap_lost),
  }
  cfg.curriculum = {}  # cap-to-mug's ramps a "crash" reward this task has not
  cfg.metrics = {
    "cap_in_target": MetricsTermCfg(func=c2o.metric_cap_in_target, reduce="last"),
    "cap_in_target_and_home": MetricsTermCfg(
      func=c2o.metric_cap_in_target_and_home, reduce="last"
    ),
    "cap_in_wrong_cell": MetricsTermCfg(
      func=c2o.metric_cap_in_wrong_cell, reduce="last"
    ),
    "grip_cam_low": MetricsTermCfg(func=c2m.metric_grip_cam_low, reduce="max"),
  }
  return cfg


def so101_cap_to_organizer_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  cfg = so101_cap_to_mug_ppo_runner_cfg()
  cfg.experiment_name = "so101_cap_to_organizer_teacher"
  return cfg
