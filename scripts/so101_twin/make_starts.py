"""Make the cap-to-mug task's bank of start states, and pictures of them.

  env -u PYTHONPATH MUJOCO_GL=egl uv run --frozen --no-sync python scripts/so101_twin/make_starts.py \
      --out /mnt/data/checkpoints/agent_101_mjlab/starts/red_cup.pt

cap_to_mug_resets.py has the families, the check each state passes and the state's layout.
Here each family gets the same share of the bank, and the random arm poses go through one
more filter the sim cannot do: its arm passes through itself, and the bench's wall is not
in it (real2sim/mujoco/sysid.py's clearance check, which the real recorder also uses).

OUTPUT: <out>, UWLab's StateBuffer.save format (data, tags, tag_names); <out>.json, the
twin they belong to and how many proposals met each condition; <out>.png, a few states of
each family. The training task reads ckpt/starts/red_cup.pt.
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from collect import TwinRenderer
from PIL import Image, ImageDraw

from mjlab.asset_zoo.robots.so_arm101 import twin
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scene import Scene
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_cfgs as cfgs
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_mdp as m
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_resets as resets

BASE_M, WALL_M = (
  0.01,
  0.02,
)  # the hand from the arm's base, the arm from the wall behind it


FOLDING = 0.6


def still_env_cfg(n: int):
  """The task's scene and physics with nothing that ends or scores an episode."""
  cfg = cfgs.so101_cap_to_mug_env_cfg(play=True, num_envs=n)
  cfg.rewards, cfg.terminations, cfg.curriculum = {}, {}, {}
  cfg.episode_length_s = 1e6
  return cfg


class Clearance:
  """Which arm poses keep off the arm's own base and the wall. The rest pose is folded onto
  the base, so the last FOLDING rad (over the five joints) on the way to it may be close."""

  def __init__(self) -> None:
    self.sysid = importlib.import_module("real2sim.mujoco.sysid")
    self.sim = self.sysid.Sim(twin.scene())
    self.rest = m.constants()["rest"][:5]

  def __call__(self, states: torch.Tensor) -> torch.Tensor:
    ok = []
    for q in resets.split(states)["joint_pos"][:, :6].cpu().numpy().astype(float):
      _, base, wall = self.sysid._clearance(self.sim, q)
      folding = np.linalg.norm(q[:5] - self.rest) < FOLDING
      ok.append((folding or base > BASE_M) and wall > WALL_M)
    return torch.tensor(ok, dtype=torch.bool, device=states.device)


def fill(env, bank, families: list[str]) -> dict:
  """The same number of states per family; the share of proposals meeting each condition."""
  clear, report = Clearance(), {}
  bank.set_tag_names(families)
  for tag, family in enumerate(families):
    need = bank.max_size * (tag + 1) // len(families) - len(bank)
    want, batches, t0 = need, [], time.time()
    while need > 0:
      states, met = resets.settled(env, family)
      states = states[: need + need // 4]  # the clearance check is slow, 1.4 ms each
      free = clear(states)
      met["clear of base and wall"] = float(free.float().mean()) if len(free) else 1.0
      start, k = bank.add(states[free][:need])
      bank.set_tags(torch.arange(start, start + k), states.new_full((k,), tag))
      need -= k
      batches.append(met)
      if len(batches) >= 20 and need == want:
        raise RuntimeError(f"no valid {family} state in {len(batches)} batches: {met}")
    report[family] = {
      "states": want,
      "proposed": len(batches) * env.num_envs,
      **{k: round(float(np.mean([b[k] for b in batches])), 3) for k in batches[0]},
    }
    print(
      f"{family}: {want} states, {time.time() - t0:.0f} s, {report[family]}", flush=True
    )
  return report


def sheet(bank, path: Path, per_family: int = 6, size: int = 300) -> None:
  """per_family random states of each family, a row each, seen from beside the arm, in the
  live twin's look (the real black mat), not the flat one the physics carries."""
  cfg = still_env_cfg(1)
  model = TwinRenderer(cfg, Scene(cfg.scene, "cpu").compile().nq).model
  data, cam = mujoco.MjData(model), mujoco.MjvCamera()
  cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = (
    (0.0, -0.2, 0.08),
    0.75,
    20,
    -25,
  )
  renderer = mujoco.Renderer(model, size, size)
  qadr = {
    k: model.jnt_qposadr[model.body(b).jntadr[0]]
    for k, b in (("cap", f"{m.CAP}/{m.CAP}"), ("mug", f"{m.MUG}/{m.MUG}"))
  }
  joints = [
    model.joint(f"{m.ROBOT}/{n}").qposadr[0]
    for n in (*twin.twin().units.URDF_JOINTS, "Jaw_flex")
  ]
  img = Image.new("RGB", (per_family * size, len(bank.tag_names) * size))
  rng = np.random.default_rng(0)
  for row, family in enumerate(bank.tag_names):
    mine = (bank.tags == row).nonzero().flatten().cpu().numpy()
    for col, i in enumerate(
      rng.choice(mine, min(per_family, len(mine)), replace=False)
    ):
      s = {k: v.cpu().numpy() for k, v in resets.split(bank.data[i]).items()}
      data.qpos[joints] = s["joint_pos"]
      for k, a in qadr.items():
        data.qpos[a : a + 7] = s[k]
      mujoco.mj_forward(model, data)
      renderer.update_scene(data, cam)
      img.paste(Image.fromarray(renderer.render()), (col * size, row * size))
    ImageDraw.Draw(img).text((8, row * size + 8), family, fill="white", font_size=24)
  img.save(path)


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--out", required=True, type=Path)
  p.add_argument("--states", type=int, default=32768)
  p.add_argument("--num-envs", type=int, default=2048)
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()
  torch.manual_seed(a.seed)
  env = ManagerBasedRlEnv(cfg=still_env_cfg(a.num_envs), device=a.device)
  env.reset()
  bank = resets.uwlab("state_buffer").StateBuffer(a.states, resets.STATE_DIM, a.device)
  report = fill(env, bank, list(resets.PROPOSE))
  bank.save(str(a.out))
  a.out.with_suffix(".json").write_text(
    json.dumps({"twin": resets.twin_id(), **report}, indent=2)
  )
  sheet(bank, a.out.with_suffix(".png"))
  print(f"wrote {len(bank)} states to {a.out}, and its .json and .png")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
