"""Score dagger.py's two-camera student on the benchmark's seeded stages, in mjlab.

  env -u PYTHONPATH MUJOCO_GL=egl uv run --frozen --no-sync python \
      scripts/so101_twin/eval_student.py --checkpoint .../student1/student.pt --out .../scores/student1

THE STAGES are the live twin's layouts of seeds 1000 on: the first 100 are the ones every
policy is scored on (sim-eval, eval_teacher.py). The arm starts at rest: the whole task.
THE GRADING is eval_teacher.py's. The student drives until the timeout, so `kept` also says
whether it goes home and stays there.
--vary: every stage its own bench and look, as in training. Without it, the twin as measured.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from dagger import Pictures, load_student, own_senses, remember, student_env_cfg
from eval_teacher import grade, report

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper


def seeded_stages(n: int, first: int = 1000) -> list[dict]:
  """The layouts the live twin's reset("random", seed) draws."""
  rows = []
  for seed in range(first, first + n):
    layout = twin.twin().layouts.random(twin.scene(), np.random.default_rng(seed), 1)
    cap, mug = layout["caps"][0], layout["mug"]
    stage = {"cap_xy": cap["xy"], "cap_up": cap["up"], "mug_xy": mug["xy"]}
    rows.append({"seed": seed, **stage, "handle_yaw_deg": mug["handle_yaw_deg"]})
  return rows


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--checkpoint", required=True, type=Path, help="a student.pt")
  p.add_argument("--out", required=True, type=Path)
  p.add_argument("--stages", type=int, default=100)
  p.add_argument("--vary", action="store_true")
  p.add_argument("--timeout", type=float, default=20.0)
  p.add_argument("--settle", type=float, default=1.0)
  p.add_argument("--workers", type=int, default=8)
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()

  stages = seeded_stages(a.stages)
  cfg = student_env_cfg(a.stages, vary=a.vary, play=True)
  del cfg.terminations[
    "success"
  ]  # the grading decides, and wants to see what comes next
  cfg.episode_length_s = a.timeout + 5.0
  if a.vary:  # play has the measured one
    dead = twin.twin().dr.RANGES["dead_time_frames"]
    cfg.actions["joint_pos"].dead_time_frames = tuple(dead)
  env = ManagerBasedRlEnv(cfg=cfg, device=a.device)
  pictures = Pictures(env, a.workers, a.vary)
  student, state = load_student(a.checkpoint, a.device)
  new = torch.ones(a.stages, dtype=torch.bool)
  past = torch.zeros(a.stages, student.past, student.senses, device=a.device)

  def policy(obs) -> torch.Tensor:
    pictures.start(new)
    new.zero_()
    act, now = student(**pictures.wait(), joints=own_senses(obs), past=past)
    past[:] = remember(past, now)
    return act

  rows = grade(RslRlVecEnvWrapper(env), policy, stages, a)
  report(rows, a, task="cap-to-cup student", trained=state["iteration"], vary=a.vary)
  print(f"  the benchmark's 100 stages: {sum(r['success'] for r in rows[:100])}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
