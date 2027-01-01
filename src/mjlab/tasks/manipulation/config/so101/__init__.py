from mjlab.asset_zoo.robots.so_arm101 import twin as _twin
from mjlab.tasks.manipulation.rl import ManipulationOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import (
  so101_push_t_camera_env_cfg,
  so101_push_t_env_cfg,
  so101_push_t_push_env_cfg,
  so101_push_t_visual_goal_env_cfg,
)
from .lift_cfgs import (
  so101_lift_t_env_cfg,
  so101_lift_t_vision_env_cfg,
)
from .rl_cfg import (
  so101_lift_t_ppo_runner_cfg,
  so101_lift_t_vision_ppo_runner_cfg,
  so101_push_t_camera_ppo_runner_cfg,
  so101_push_t_ppo_runner_cfg,
  so101_push_t_push_ppo_runner_cfg,
  so101_push_t_visual_goal_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Mjlab-Push-T-So101",
  env_cfg=so101_push_t_env_cfg(),
  play_env_cfg=so101_push_t_env_cfg(play=True),
  rl_cfg=so101_push_t_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Push-T-So101-Camera",
  env_cfg=so101_push_t_camera_env_cfg(),
  play_env_cfg=so101_push_t_camera_env_cfg(play=True),
  rl_cfg=so101_push_t_camera_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Push-T-So101-Push",
  env_cfg=so101_push_t_push_env_cfg(),
  play_env_cfg=so101_push_t_push_env_cfg(play=True),
  rl_cfg=so101_push_t_push_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Push-T-So101-Visual-Goal",
  env_cfg=so101_push_t_visual_goal_env_cfg(),
  play_env_cfg=so101_push_t_visual_goal_env_cfg(play=True),
  rl_cfg=so101_push_t_visual_goal_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Lift-T-So101",
  env_cfg=so101_lift_t_env_cfg(),
  play_env_cfg=so101_lift_t_env_cfg(play=True),
  rl_cfg=so101_lift_t_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Lift-T-So101-Rgb",
  env_cfg=so101_lift_t_vision_env_cfg(cam_type="rgb"),
  play_env_cfg=so101_lift_t_vision_env_cfg(cam_type="rgb", play=True),
  rl_cfg=so101_lift_t_vision_ppo_runner_cfg(),
  runner_cls=ManipulationOnPolicyRunner,
)

# Cap-to-mug on the agent_101 digital twin. It needs the twin (agent_101/sim/real2sim,
# see asset_zoo/robots/so_arm101/twin.py); registered only where it is on disk.
if (_twin_root := _twin.AGENT101 / "sim" / "real2sim").is_dir():
  from .cap_to_mug_cfgs import (
    so101_cap_to_mug_env_cfg,
    so101_cap_to_mug_points_env_cfg,
    so101_cap_to_mug_points_ppo_runner_cfg,
    so101_cap_to_mug_ppo_runner_cfg,
    so101_cap_to_mug_sgs_env_cfg,
    so101_cap_to_mug_sgs_ppo_runner_cfg,
  )

  register_mjlab_task(
    task_id="Mjlab-CapToMug-So101-Twin",
    env_cfg=so101_cap_to_mug_env_cfg(),
    play_env_cfg=so101_cap_to_mug_env_cfg(play=True),
    rl_cfg=so101_cap_to_mug_ppo_runner_cfg(),
    runner_cls=ManipulationOnPolicyRunner,
  )

  register_mjlab_task(
    task_id="Mjlab-CapToMug-So101-Twin-Points",
    env_cfg=so101_cap_to_mug_points_env_cfg(),
    play_env_cfg=so101_cap_to_mug_points_env_cfg(play=True),
    rl_cfg=so101_cap_to_mug_points_ppo_runner_cfg(),
    runner_cls=ManipulationOnPolicyRunner,
  )

  # -Fast: coarser physics and success by part, for the first stage; the plain one resumes
  # from its checkpoints, and -Dr, where every env has its own arm, weights and surfaces,
  # from the plain one's.
  for name, substeps, vary in (
    ("", _twin.RL_SUBSTEPS, False),
    ("-Fast", _twin.RL_FAST_SUBSTEPS, False),
    ("-Dr", _twin.RL_SUBSTEPS, True),
  ):
    register_mjlab_task(
      task_id=f"Mjlab-CapToMug-So101-Twin-Sgs{name}",
      env_cfg=so101_cap_to_mug_sgs_env_cfg(
        substeps=substeps, vary=vary, by_part=name == "-Fast"
      ),
      play_env_cfg=so101_cap_to_mug_sgs_env_cfg(
        play=True, substeps=substeps, vary=vary
      ),
      rl_cfg=so101_cap_to_mug_sgs_ppo_runner_cfg(),
      runner_cls=ManipulationOnPolicyRunner,
    )

  from .cap_to_organizer_cfgs import (
    so101_cap_to_organizer_env_cfg,
    so101_cap_to_organizer_ppo_runner_cfg,
  )

  register_mjlab_task(
    task_id="Mjlab-CapToOrganizer-So101-Twin",
    env_cfg=so101_cap_to_organizer_env_cfg(),
    play_env_cfg=so101_cap_to_organizer_env_cfg(play=True),
    rl_cfg=so101_cap_to_organizer_ppo_runner_cfg(),
    runner_cls=ManipulationOnPolicyRunner,
  )
