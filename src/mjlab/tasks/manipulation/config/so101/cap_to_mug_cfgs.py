"""Cap-to-mug on the agent_101 digital twin: env and PPO configs.

Mjlab-CapToMug-So101-Twin is the STATE TEACHER: actor and critic see privileged state
(the cap and mug poses, finger contacts). A two-camera student distils from it later.

Physics: the twin at the measured RL settings (twin.RL_*): dt 1/900, 30 substeps per
control step, so the policy acts at the robot's 30 Hz.

Action: an integrated joint target per joint (cap_to_mug_mdp.IntegratedJointPosition
ActionCfg), clipped to MAX_ARM_SPEED on the arm (the identified servo slews at 5.3
rad/s) and 0.2 rad per frame on the jaw.

Rewards, in stages: reach the cap, close the jaw there, both fingers on it, lift it
over the rim, carry it over the mug's axis, lower it in, have it inside (the
twin's cap_in_mug), let go, get clear of the mug, then return to the rest pose and stay
still. Penalties: action rate, pushing an arm target into a clamp, joint limits,
pushing the mug, ending in a crash (ramped in once the task is learned). Episodes end
on time (20 s; the demos took 10-30 s), a tipped mug or a lost cap.
"""

from __future__ import annotations

import math
from dataclasses import replace
from functools import partial

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from . import cap_to_mug_mdp as c2m
from . import cap_to_mug_resets as resets
from .rl_cfg import so101_push_t_ppo_runner_cfg

ARM = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
ACTION_SCALE = {**dict.fromkeys(ARM, 0.05), "Jaw": 0.1}  # rad per 30 Hz frame
# The operator's 90th-percentile joint speed in cap_to_mug_real_50 is 0.7-1.3 rad/s
# (8.6-18 s a demo). Clipped at 3 rad/s (raw actions are unbounded), model_3700 ran most
# joints at 2-3 rad/s and did the task in 2.1 s; ~10% of episodes tipped the mug or lost
# the cap.
MAX_ARM_SPEED = 1.0  # rad/s
_ARM_STEP = MAX_ARM_SPEED / 30
ACTION_CLIP = {**dict.fromkeys(ARM, (-_ARM_STEP, _ARM_STEP)), "Jaw": (-0.2, 0.2)}
# Wrist_Roll's target stays where the operator kept it: the 0.5-99.5% range of
# cap_to_mug_real_50 (-2.93..-0.93 rad, rest -1.43) plus a little. Unlimited, the teacher
# grasped rolled ~180 deg from rest, the grip camera under the gripper and at the table.
WRIST_ROLL_RANGE = (-2.95, -0.90)


def _finger_sensor(name: str, pattern: str) -> ContactSensorCfg:
  return ContactSensorCfg(
    name=name,
    primary=ContactMatch(mode="geom", pattern=pattern, entity=c2m.ROBOT),
    secondary=ContactMatch(mode="body", pattern=c2m.CAP, entity=c2m.CAP),
    fields=("found",),
    reduce="none",
    num_slots=1,
  )


def _state_terms(noise: bool) -> dict[str, ObservationTermCfg]:
  def n(x: float):
    return Unoise(n_min=-x, n_max=x) if noise else None

  return {
    "joint_pos": ObservationTermCfg(func=c2m.obs_joint_pos, noise=n(0.01)),
    "joint_vel": ObservationTermCfg(func=c2m.obs_joint_vel, noise=n(0.5)),
    "ee": ObservationTermCfg(func=c2m.obs_ee, noise=n(0.005)),
    "cap_from_ee": ObservationTermCfg(func=c2m.obs_cap_from_ee, noise=n(0.005)),
    "rim_from_ee": ObservationTermCfg(func=c2m.obs_rim_from_ee, noise=n(0.005)),
    "cap_from_rim": ObservationTermCfg(func=c2m.obs_cap_from_rim, noise=n(0.005)),
    "cap_up": ObservationTermCfg(func=c2m.obs_cap_up),
    "handle": ObservationTermCfg(func=c2m.obs_handle),
    "fingers_on_cap": ObservationTermCfg(func=c2m.obs_fingers_on_cap),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }


def so101_cap_to_mug_env_cfg(
  play: bool = False,
  num_envs: int = 4096,
  p_open: float = 0.5,
  max_cap_mug: float | None = None,
  substeps: int = twin.RL_SUBSTEPS,
) -> ManagerBasedRlEnvCfg:
  """The state teacher. p_open: share of caps lying open side up, as the twin's layouts
  (and so sim-eval's stages) draw them. Its collision is the same solid cylinder either
  way, as in the twin; what flips is the observed cap_up, the look, and the hollow cap's
  centre of mass, 2.3 mm toward its closed top. max_cap_mug: cap-mug distance cap, for a
  curriculum."""
  joints = tuple(twin.twin().units.URDF_JOINTS)
  scene = twin.scene_cfg(
    num_envs=num_envs,
    substeps=substeps,
    n_caps=1,
    joint_pos=c2m.rest_joint_pos(),
    sensors=(
      _finger_sensor("fixed_finger_cap", r"fixed_finger_\d+"),
      _finger_sensor("moving_finger_cap", r"moving_finger_\d+"),
    ),
  )
  observations = {
    "actor": ObservationGroupCfg(_state_terms(noise=True), enable_corruption=not play),
    "critic": ObservationGroupCfg(_state_terms(noise=False), enable_corruption=False),
  }
  # The servo's dead time and slew (twin.servo_goal_path): play (eval_teacher, collect)
  # runs the identified one, as the live twin does; training draws the live twin's
  # DR range per episode (live/dr.py), which also covers the real loop's extra latency.
  dead, slew = twin.servo_goal_path()
  dead_range = (
    (dead, dead) if play else tuple(twin.twin().dr.RANGES["dead_time_frames"])
  )
  actions = {
    "joint_pos": c2m.IntegratedJointPositionActionCfg(
      entity_name=c2m.ROBOT,
      actuator_names=joints,
      scale=ACTION_SCALE,
      clip=ACTION_CLIP,
      target_limits={"Wrist_Roll": WRIST_ROLL_RANGE},
      dead_time_frames=dead_range,
      max_velocity=slew,
    )
  }
  dry, dry_per_load = twin.dry_friction()
  events = {
    "servo_friction": EventTermCfg(
      func=c2m.servo_friction,
      mode="step",
      params={"base": dry, "per_load": dry_per_load},
    ),
    # First of the resets: it logs the ending episodes' success, and reset_arm would already have put
    # the arm back at rest, making cap_in_mug_and_home read the same as cap_in_mug.
    "reset_layout": EventTermCfg(
      func=c2m.reset_layout,
      mode="reset",
      params={"p_open": p_open, "max_cap_mug": max_cap_mug},
    ),
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {},
        "velocity_range": {},
        "asset_cfg": SceneEntityCfg(c2m.ROBOT),
      },
    ),
    "reset_arm": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (0.0, 0.0),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg(c2m.ROBOT, joint_names=(".*",)),
      },
    ),
  }
  rewards = {
    "reach": RewardTermCfg(func=c2m.reward_reach, weight=1.0),
    "close": RewardTermCfg(func=c2m.reward_close, weight=0.5),
    # 2, not 0.5: with the cap at GRASP_POINT, a jaw left half shut (0.46 rad) already
    # earned 0.72 of close, and closing the last 0.36 rad onto it added ~0.15 + 0.5, so a
    # clean run held it there, the moving finger off the cap, and never grasped.
    "grasp": RewardTermCfg(func=c2m.reward_grasp, weight=2.0),
    # 6, not 2: each stage should pay more than the one before. At grasp 2 = lift 2 a run
    # held the cap 8 mm up for 600 iterations, elbow and wrist pitch at their limits, though
    # a scripted lift from its grasps kept the cap in 100% of them.
    "lift": RewardTermCfg(func=c2m.reward_lift, weight=6.0),
    "carry": RewardTermCfg(func=c2m.reward_carry, weight=4.0),
    "lower": RewardTermCfg(func=c2m.reward_lower, weight=4.0),
    "in_mug": RewardTermCfg(func=c2m.reward_in_mug, weight=10.0),
    # 5, not 0.5: at 0.5 opening was <3% of the ~18/step a held cap in the mug earns,
    # and 500 iterations never moved the jaw.
    "release": RewardTermCfg(func=c2m.reward_release, weight=5.0),
    "clear": RewardTermCfg(
      func=c2m.reward_clear, weight=2.0, params={"from_floor": True}
    ),
    # 10, not 3: at 3 finishing the trip home was ~5% of the ~25/step a placed, released
    # cap earns; the arm stopped 1.5 rad short of a path a scripted move took 93% safely.
    "home": RewardTermCfg(func=c2m.reward_home, weight=10.0),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
    # The crash-penalised policy held arm joints still by pushing their targets into a
    # clamp (raw ~2; a full-speed step needs 0.67), and the wrist roll stayed pinned at
    # -0.90, 0.53 rad from rest: 0% home at iteration 3300 with 93% placed. Only the push
    # past a full step pays, on the arm only: an L2 on all six raw actions, added from
    # 3300, got it home but doubled the drops and stalls before placing (the jaw squeezes
    # by holding its target at the closed clamp).
    "action_excess": RewardTermCfg(
      func=c2m.penalty_action_excess,
      weight=-0.2,
      params={"n": len(ARM), "limit": _ARM_STEP / ACTION_SCALE[ARM[0]]},
    ),
    "joint_limits": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-1.0,
      params={"asset_cfg": SceneEntityCfg(c2m.ROBOT, joint_names=joints)},
    ),
    "mug_moved": RewardTermCfg(func=c2m.penalty_mug_moved, weight=-2.0),
    # -100 per tipped mug or lost cap (x dt = 1/30): about what a finished episode is
    # worth at gamma 0.99. Losing the rest of the episode alone cost a crash 1-2 s in
    # little, the payoff being discounted, and ~10% of episodes crashed.
    "crash": RewardTermCfg(func=mdp.is_terminated, weight=-3000.0),
  }
  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "mug_tipped": TerminationTermCfg(func=c2m.mug_tipped),
    "cap_lost": TerminationTermCfg(func=c2m.cap_lost),
  }
  # From the start, the crash penalty kept it from ever grasping (1263 iterations); without
  # it, it grasped by 200 and placed by 550. So it ramps in once the task is learned.
  # Steps are env steps: 24 per iteration.
  curriculum = {
    "crash_weight": CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "crash",
        "stages": [
          {"step": 0, "weight": 0.0},
          {"step": 800 * 24, "weight": -300.0},
          {"step": 1100 * 24, "weight": -1000.0},
          {"step": 1400 * 24, "weight": -3000.0},
        ],
      },
    ),
  }
  return ManagerBasedRlEnvCfg(
    scene=scene,
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    # reduce="last", computed each step before any reset: logging them from the reset
    # event read a state sim.reset had already restored, so "and_home" was always 0.
    metrics={
      "cap_in_mug": MetricsTermCfg(func=c2m.metric_cap_in_mug, reduce="last"),
      "cap_in_mug_and_home": MetricsTermCfg(
        func=c2m.metric_cap_in_mug_and_home, reduce="last"
      ),
      # reduce="max": the share of episodes in which it ever came that low.
      "grip_cam_low": MetricsTermCfg(func=c2m.metric_grip_cam_low, reduce="max"),
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name=c2m.ROBOT,
      body_name="gripper",
      distance=0.9,
      elevation=-35.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=twin.RL_NCONMAX,
      njmax=twin.RL_NJMAX,
      mujoco=MujocoCfg(**twin.mujoco_cfg_kwargs(substeps, **twin.RL_SOLVER)),
    ),
    decimation=substeps,
    episode_length_s=20.0,
  )


def so101_cap_to_mug_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The state PPO the SO-101 Push-T/Lift-T tasks use: 256-256-128, sigma >= 0.2."""
  cfg = so101_push_t_ppo_runner_cfg()
  cfg.experiment_name = "so101_cap_to_mug_teacher"
  cfg.max_iterations = 3_000
  return cfg


def so101_cap_to_mug_points_env_cfg(
  play: bool = False, **kwargs
) -> ManagerBasedRlEnvCfg:
  """The state teacher's task, but the actor sees the scene as points (the SGS paper's
  point-cloud teacher, arXiv 2610.12465): its joints, gripper position and last action,
  plus the cap's and the mug's surfaces in the gripper frame (c2m.obs_points). No poses,
  handle yaw, cap side or finger contacts: what a camera student can recover. The
  critic keeps the full state."""
  cfg = so101_cap_to_mug_env_cfg(play=play, **kwargs)
  state = _state_terms(noise=True)
  proprio = {k: state[k] for k in ("joint_pos", "joint_vel", "ee", "actions")}
  cfg.observations["actor"] = ObservationGroupCfg(proprio, enable_corruption=not play)
  cfg.observations["points"] = ObservationGroupCfg(
    {
      "points": ObservationTermCfg(
        func=c2m.obs_points,
        # 2 mm per point and step while training, as SGS noised theirs.
        params={"n_cap": 64, "n_mug": 128, "noise": 0.0 if play else 0.002},
      )
    },
    enable_corruption=False,
  )
  return cfg


def so101_cap_to_mug_points_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """The state teacher's PPO with a PointNet (32-64-128, max-pooled) in the actor."""
  cfg = so101_cap_to_mug_ppo_runner_cfg()
  cfg.actor.class_name = "mjlab.rl.pointnet:PointNetModel"
  cfg.actor.cnn_cfg = {"dims": (32, 64, 128)}
  cfg.obs_groups = {"actor": ("actor", "points"), "critic": ("critic",)}
  cfg.experiment_name = "so101_cap_to_mug_points_teacher"
  return cfg


BANK = twin.AGENT101 / "ckpt/starts/red_cup.pt"  # scripts/so101_twin/make_starts.py


# What 20 real trials showed (RL_PLAN.md, 2027-01-01): the plastic is far more slippery than
# the handbook's 0.3-0.4, and the gripper bends the cap's open end in. At about 0.1 and 5 deg
# an old student loses its first grasp as often as on the arm, with the open side up.
CAP_FRICTION = (0.08, 0.3)
CAP_BENDS = (0, 1, 2, 3, 4, 5, 6)  # deg
# On the arm the gripper overshoots the cap by ~1 cm while it closes, which the twin shows only
# when the arm answers 4-6 frames late. The identified 0.36 and the camera's 1.4-2.3 do not
# explain it: why is open, so the policy learns to wait for the arm.
DEAD_TIME = (0.36, 5.0)  # frames


def _variation() -> dict[str, EventTermCfg]:
  """What the real bench may differ by, as OmniReset: the servos' identified numbers +-20%,
  and wider where nothing measured them (the weights, the surfaces' friction, live/dr.py's
  ranges). Drawn once per env, so a run sees as many benches as it has envs."""
  known, ranges = (0.8, 1.2), twin.twin().dr.RANGES
  bias = math.radians(ranges["sensor_bias_deg"])
  servos = SceneEntityCfg(
    c2m.ROBOT, joint_names=tuple(twin.twin().units.URDF_JOINTS), preserve_order=True
  )

  def event(func, **params) -> EventTermCfg:
    return EventTermCfg(func=func, mode="startup", params=params)

  def weight(name: str, low: float, high: float, now: float) -> EventTermCfg:
    # kg. pseudo_inertia scales mass and inertia together, by exp(2 alpha).
    alpha = (0.5 * math.log(low / now), 0.5 * math.log(high / now))
    body = SceneEntityCfg(name, body_names=(name,))
    return event(dr.pseudo_inertia, alpha_range=alpha, asset_cfg=body)

  def surface(name: str, geoms: str, **how) -> EventTermCfg:
    how = how or {"ranges": ranges["contact_friction_gain"], "operation": "scale"}
    asset = SceneEntityCfg(name, geom_names=(geoms,))
    return event(dr.geom_friction, shared_random=True, asset_cfg=asset, **how)

  return {
    "vary_gains": event(
      dr.pd_gains, kp_range=known, kd_range=known, asset_cfg=SceneEntityCfg(c2m.ROBOT)
    ),
    "vary_effort": event(
      dr.effort_limits,
      effort_limit_range=ranges["effort_gain"],
      asset_cfg=SceneEntityCfg(c2m.ROBOT),
    ),
    "vary_damping": event(
      dr.joint_damping, ranges=known, operation="scale", asset_cfg=servos
    ),
    "vary_armature": event(
      dr.joint_armature, ranges=known, operation="scale", asset_cfg=servos
    ),
    "vary_friction": event(c2m.vary_servo_friction, gain=known),
    # OmniReset's range. A twin whose gripper was 2.3x too fast cost the first student.
    "vary_gripper": event(c2m.vary_gripper, gain=(0.5, 2.0)),
    "vary_encoders": event(dr.encoder_bias, bias_range=(-bias, bias), asset_cfg=servos),
    "vary_cap": weight(c2m.CAP, 0.0015, 0.003, twin.scene().cap_dims()["mass"]),
    "vary_cup": weight(c2m.MUG, 0.005, 0.018, twin.mug_dims()["mass"]),
    "vary_cap_surface": surface(
      c2m.CAP,
      "cap0_collision",
      ranges=CAP_FRICTION,
      operation="abs",
      distribution="log_uniform",
    ),
    "vary_cap_bend": event(c2m.vary_cap_bend),
    "vary_cup_surface": surface(c2m.MUG, "mug_(floor|wall).*"),
    # MuJoCo takes the larger of two surfaces' friction: below all others, so that the cap's
    # and the cup's count.
    "vary_finger_surface": surface(
      c2m.ROBOT,
      "(fixed|moving)_finger_.*",
      ranges=(CAP_FRICTION[0],) * 2,
      operation="abs",
    ),
    "vary_table_surface": surface(c2m.ROBOT, "table_top"),
  }


def so101_cap_to_mug_sgs_env_cfg(
  play: bool = False,
  num_envs: int = 16384,
  vary: bool = False,
  by_part: bool = False,
  **kwargs,
) -> ManagerBasedRlEnvCfg:
  """The task the way OmniReset (arXiv 2603.15789) and SGS (2610.12465) train one: one
  success reward with SGS's weights and nothing about how to get there, episodes that start
  all along the task (cap_to_mug_resets), 10 Hz decisions and SGS's point-cloud actor. It ends
  with the arm back at rest: on the real arm a script's way home knocked the cup over in 3 of
  11 wins. play starts at rest on the task's own layouts.
  vary: every env its own arm, weights and surfaces (_variation), for the last stage.
  by_part: the way home is learned beside the rest, not before it, for the first stage."""
  cfg = so101_cap_to_mug_points_env_cfg(play=play, num_envs=num_envs, **kwargs)
  # Random play averages at most 6 contacts per env (a shared pool) and peaked at 634 rows in
  # one env, a policy in training at 1062. Less memory than twin.RL_NCONMAX and RL_NJMAX.
  cfg.sim.nconmax, cfg.sim.njmax = 48, 1100
  if not play:
    # At most 2.4 per env with every gripper holding a cap. A third of the GPU memory that
    # 48 of them take, but too few for a single env.
    cfg.sim.nccdmax = 8
  action = cfg.actions["joint_pos"]
  assert isinstance(action, c2m.IntegratedJointPositionActionCfg)
  action.frames = 3
  # An action of 1 turns a joint 0.05 rad in a decision, about 1 cm at the fingers (SGS: 2),
  # and 2 is the speed limit, on the arm and the jaw. ACTION_SCALE's limit is 0.67: noise of
  # 1 ran half the joints at full speed, too rough to close on a cap, and past the limit
  # nothing kept the noise from growing (to 5).
  action.scale = {**ACTION_SCALE, **dict.fromkeys(ARM, 0.05 / action.frames)}
  # The policy sees its last action as the speed limit cut it, as the student does: a
  # teacher used to seeing the rest wins 91% instead of 96% where dagger.py cuts it.
  cfg.observations["actor"].terms["actions"].clip = (-2.0, 2.0)
  cfg.decimation *= action.frames
  cfg.episode_length_s = 15.0
  if not play:
    cfg.events = {
      "servo_friction": cfg.events["servo_friction"],
      "start": EventTermCfg(
        func=resets.start_from_bank,
        mode="reset",
        # The fast port's settings for one GPU, where a state is visited ~100 times a run:
        # SGS remembers 100 episodes, with kappa 1, temperature 2 and no uniform share.
        params={
          "bank": str(BANK),
          "memory": 16,
          "kappa": 3.0,
          "temperature": 1.0,
          "uniform": 0.03,
        },
      ),
    }
  if vary:
    action.dead_time_frames = DEAD_TIME
    cfg.events.update(_variation())
    cap = cfg.scene.entities[c2m.CAP]
    cap.spec_fn = partial(cap.spec_fn, bends=CAP_BENDS)
  arm = SceneEntityCfg(c2m.ROBOT, joint_names=ARM)
  failures = ("mug_tipped", "cap_lost", "too_fast")
  cfg.rewards = {
    "success": RewardTermCfg(
      func=c2m.ended_by, weight=100.0, params={"terms": ("success",)}
    ),
    "failure": RewardTermCfg(
      func=c2m.ended_by, weight=-1.0, params={"terms": failures}
    ),
    "action": RewardTermCfg(  # the excess over 0: the plain L2
      func=c2m.penalty_action_excess, weight=-1e-5, params={"n": 6, "limit": 0.0}
    ),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-1e-4),
    "joint_vel": RewardTermCfg(
      func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": arm}
    ),
  }
  done = resets.part_done if by_part and not play else c2m.finished
  cfg.terminations["success"] = TerminationTermCfg(func=done)
  cfg.terminations["too_fast"] = TerminationTermCfg(  # twice the servo's speed, as SGS
    func=c2m.too_fast, params={"limit": 2 * twin.servo_goal_path()[1]}
  )
  cfg.curriculum = {}
  del cfg.metrics["cap_in_mug_and_home"]
  return cfg


def so101_cap_to_mug_sgs_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """SGS's PPO (UWLab nist/agents/rsl_rl_ppo_cfg.py): its network, rates and exploration
  noise that depends on the state, over the PointNet above. The fast port's: many envs with
  short rollouts (16384 x 8 is SGS's 131K steps) and noise of at least 0.1. At most 2, the
  action's speed limit: more is only more full-speed moves."""
  cfg = so101_cap_to_mug_points_ppo_runner_cfg()
  for net in (cfg.actor, cfg.critic):
    net.hidden_dims = (512, 256, 128, 64)
  cfg.actor.distribution_cfg = {
    "class_name": "HeteroscedasticGaussianDistribution",
    "init_std": 1.0,
    "std_type": "log",
    "std_range": (0.1, 2.0),
  }
  cfg.algorithm = replace(cfg.algorithm, entropy_coef=6e-3, learning_rate=1e-4)
  cfg.num_steps_per_env = 8
  cfg.experiment_name = "so101_cap_to_mug_sgs"
  return cfg
