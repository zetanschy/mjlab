"""Train the two-camera cap-to-cup student from the point-cloud teacher, by DAgger.

  env -u PYTHONPATH MUJOCO_GL=egl uv run --frozen --no-sync python scripts/so101_twin/dagger.py \
      --teacher .../stageC/model_1499.pt --out /mnt/data/.../students/dagger1

As SGS (arXiv 2610.12465, C.3) and UWLab's rsl_rl/dagger.py: the student drives half of the
envs, the teacher drives the rest, and every decision is labelled with what the teacher would
have done there. A 16th of the envs are the student's alone and never trained on: their
success is the honest one. Each decision goes into a buffer of the last ones, which the
student trains on while the next pictures are drawn.

THE STUDENT sees what the arm has: the front and grip pictures, the joint readings and its own
last action. One ResNet-18 per camera, from ImageNet's weights, then an MLP. While training,
it must also tell from the pictures alone where the cap and the cup are. With --past 30 it
remembers 3 s: what its eyes and joints told it at each decision, read by a GRU. On the real
arm the cap was out of both cameras' sight for most of 3 of 20 trials.

THE PICTURES are the live twin's look, by MuJoCo's own renderer (collect.TwinRenderer), in
--workers processes: mujoco_warp's are flat, and a student of those scored 0/20 there.

WHAT VARIES (--plain: nothing): the bench of -Sgs-Dr, one per env; per episode the lights, the
camera mounts, every surface and the arm's cables (looks.py), and how late each camera is; per
picture the zoom, exposure, colour balance, blur and noise (augment).

ON A ROBOT: the run ends by writing student.ts (export), which ./robot sim-eval and the web UI
load. eval_student.py scores the .pt here.

ONCE HOME, the cap in the cup, the label is to hold still, and the episode goes on for HOLD
decisions. The teacher never learned what to do there; the student has to stop.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import wandb
from collect import local_qpos
from looks import LooksRenderer
from PIL import Image
from student import contract
from torch import nn

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_cfgs as cfgs
from mjlab.tasks.manipulation.config.so101 import cap_to_mug_mdp as m
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply_inverse

TASK = "Mjlab-CapToMug-So101-Twin-Sgs"
SIZES = {
  "front": (224, 168),
  "grip": (160, 120),
}  # (width, height); the cap is ~7 px wide
SS = 2  # render supersampling
HOLD = 15  # decisions (1.5 s) at home, once done
LIMIT = 2.0  # an action's speed limit: past it, every action is the same move
LATE = (
  3.0  # frames: how old a picture can be. The real ones are 2.3 (front) and 1.4 (grip)
)
ACT_STD = 0.1  # the student's noise where it is trained, as UWLab's
RESNET18 = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


# --- the task -------------------------------------------------------------------------


class Finished:
  """Success: `hold` decisions ago the arm was home with the cap in the cup, and the cap is
  still there. `since`: decisions since then, 0 before it."""

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv) -> None:
    del cfg
    self.since = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.since[slice(None) if env_ids is None else env_ids] = 0

  def __call__(self, env: ManagerBasedRlEnv, hold: int) -> torch.Tensor:
    self.since += (self.since > 0) | m.finished(env)
    return (self.since > hold) & m.cap_in_mug(env)


def student_env_cfg(num_envs: int, vary: bool = True, play: bool = False):
  """The teacher's task with the episodes going on once the arm is home. Every start state is
  equally likely: the sampler's preference for the hard ones is the teacher's."""
  cfg = cfgs.so101_cap_to_mug_sgs_env_cfg(num_envs=num_envs, vary=vary, play=play)
  cfg.rewards = {}
  cfg.terminations["success"] = TerminationTermCfg(func=Finished, params={"hold": HOLD})
  cfg.episode_length_s += HOLD / 10
  if not play:
    cfg.events["start"].params["uniform"] = 1.0
  return cfg


def load_teacher(vec: RslRlVecEnvWrapper, checkpoint: Path, device: str):
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(vec, asdict(load_rl_cfg(TASK)), device=device)
  runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=device)
  return runner.alg.actor.eval()


def sane(obs):
  """The observations, with numbers a network can take (the largest are ~10). After 9M
  decisions one was not finite, just after the env had reset a broken simulation, and the
  teacher's noise stopped the run. How it got past that reset is not known."""
  return obs.apply(lambda x: x.nan_to_num().clamp(-100, 100))


def where_they_are(env: ManagerBasedRlEnv) -> torch.Tensor:
  """(envs, 9) dm: the cap and the cup's rim from the arm's base, as the front camera sees
  them, and the cap from the gripper, as the grip camera does."""
  robot, base = env.scene[m.ROBOT], env.scene.env_origins
  k = robot.find_bodies("gripper")[0][0]
  cap = m.cap_centre_w(env)
  seen = quat_apply_inverse(
    robot.data.body_link_quat_w[:, k], cap - robot.data.body_link_pos_w[:, k]
  )
  where = 10 * torch.cat([cap - base, m.rim_centre_w(env) - base, seen], dim=-1)
  return where.nan_to_num().clamp(-10, 10)  # 1 m: see sane


# --- the pictures ---------------------------------------------------------------------


def _draw_envs(mine: range, nq: int, qpos, images, pipe) -> None:
  """A worker: draws its envs' pictures from the shared qpos each time it is told to."""
  qpos = np.frombuffer(qpos, np.float32).reshape(len(SIZES), -1, nq)
  n = qpos.shape[1]
  out = {
    c: np.frombuffer(images[c], np.uint8).reshape(n, h, w, 3)
    for c, (w, h) in SIZES.items()
  }
  renderer = LooksRenderer(student_env_cfg(1, play=True), nq, SIZES, SS)
  looks: dict[int, dict] = {}
  while True:
    try:
      seeds = pipe.recv()
    except EOFError:  # the training ended
      return
    for i in mine:
      if seeds[i] >= 0:
        looks[i] = renderer.draw(np.random.default_rng(seeds[i]))
      if i in looks:
        renderer.look(looks[i])
      for k, (c, x) in enumerate(out.items()):
        renderer.frame(qpos[k, i], {c: x[i]})
    pipe.send(True)


class Pictures:
  """What the two cameras of every env see. start() has the workers draw them, wait()
  returns them, and the caller can train in between."""

  def __init__(self, env: ManagerBasedRlEnv, workers: int, vary: bool) -> None:
    n, self.env, self.vary = env.num_envs, env, vary
    ctx, nq = mp.get_context("forkserver"), env.sim.mj_model.nq
    ctx.set_forkserver_preload(["collect"])  # the workers share its imports: 1.3 GB
    qpos = ctx.RawArray("f", len(SIZES) * n * nq)
    images = {c: ctx.RawArray("B", n * h * w * 3) for c, (w, h) in SIZES.items()}
    self.qpos = torch.frombuffer(qpos, dtype=torch.float32).view(len(SIZES), n, nq)
    self.last = local_qpos(env)
    self.late = torch.zeros(len(SIZES), n, 1, device=env.device)  # in decisions
    self.images = {
      c: torch.frombuffer(images[c], dtype=torch.uint8).view(n, h, w, 3)
      for c, (w, h) in SIZES.items()
    }
    self.pipes = []
    for k in range(workers):
      ours, theirs = ctx.Pipe()
      args = (range(k, n, workers), nq, qpos, images, theirs)
      ctx.Process(target=_draw_envs, args=args, daemon=True).start()
      theirs.close()  # so that a worker that dies is an error here, not a long wait
      self.pipes.append(ours)

  def start(self, new: torch.Tensor) -> None:
    """new: the envs whose episode just started, which get a look of their own."""
    new = new.to(self.env.device)
    if self.vary:
      late = LATE / 3 * torch.rand_like(self.late)
      self.late = torch.where(new[:, None], late, self.late)
    now = local_qpos(self.env)
    self.last[new] = now[new]
    # Between two decisions, 0.1 s apart, everything moves nearly in a straight line.
    self.qpos[:] = torch.lerp(now, self.last, self.late)
    self.last = now
    seeds = torch.randint(2**31, new.shape)
    seeds = torch.where(new.cpu() & self.vary, seeds, -1).tolist()
    for p in self.pipes:
      p.send(seeds)

  def wait(self) -> dict[str, torch.Tensor]:
    for p in self.pipes:
      p.recv()
    return {c: x.to(self.env.device) for c, x in self.images.items()}


def augment(x: torch.Tensor) -> torch.Tensor:
  """(B, 3, H, W) in [0, 1], each picture its own: what differs between two real cameras."""

  def u(lo: float, hi: float, channels: int = 1) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(len(x), channels, 1, 1, device=x.device)

  zoom = torch.eye(2, 3, device=x.device) * u(0.98, 1.02)[:, 0]
  grid = F.affine_grid(zoom, list(x.shape), align_corners=False)
  x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
  k = torch.tensor([0.12, 0.23, 0.30, 0.23, 0.12], device=x.device)  # sigma 1.5 px
  k = torch.outer(k, k).expand(3, 1, 5, 5)
  x = torch.lerp(x, F.conv2d(F.pad(x, (2,) * 4, "replicate"), k, groups=3), u(0, 1))
  x = x * u(0.6, 1.4) * u(0.85, 1.15, 3)  # exposure, white balance
  mean = x.mean(dim=(1, 2, 3), keepdim=True)
  x = mean + (x - mean) * u(0.75, 1.25)  # contrast
  grey = x.mean(dim=1, keepdim=True)
  x = grey + (x - grey) * u(0.5, 1.5)  # saturation
  return (x + 0.015 * torch.randn_like(x)).clamp(0, 1)


# --- the student ----------------------------------------------------------------------


class Block(nn.Module):
  def __init__(self, c_in: int, c: int, stride: int) -> None:
    super().__init__()
    self.conv1 = nn.Conv2d(c_in, c, 3, stride, 1, bias=False)
    self.bn1 = nn.BatchNorm2d(c)
    self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
    self.bn2 = nn.BatchNorm2d(c)
    self.downsample = (
      nn.Sequential(nn.Conv2d(c_in, c, 1, stride, bias=False), nn.BatchNorm2d(c))
      if stride > 1
      else nn.Identity()
    )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
    return F.relu(y + self.downsample(x))


class ResNet18(nn.Module):
  """torchvision's ResNet-18 up to its last feature map, with its names, so that its
  ImageNet weights load. The batch norms stay as ImageNet left them, as UWLab's."""

  def __init__(self) -> None:
    super().__init__()
    self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
    self.bn1 = nn.BatchNorm2d(64)
    self.layer1 = nn.Sequential(Block(64, 64, 1), Block(64, 64, 1))
    self.layer2 = nn.Sequential(Block(64, 128, 2), Block(128, 128, 1))
    self.layer3 = nn.Sequential(Block(128, 256, 2), Block(256, 256, 1))
    self.layer4 = nn.Sequential(Block(256, 512, 2), Block(512, 512, 1))

  def train(self, mode: bool = True) -> ResNet18:
    super().train(mode)
    for b in self.modules():
      if isinstance(b, nn.BatchNorm2d):
        b.eval().requires_grad_(False)
    return self

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1)
    return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class Eye(nn.Module):
  """A camera's (B, 3, H, W) pictures in [0, 1] -> (B, out). The feature map is flattened,
  not averaged as UWLab's: the cap is a few pixels, and where it is matters."""

  def __init__(self, w: int, h: int, out: int) -> None:
    super().__init__()
    self.trunk = ResNet18()
    cells = math.ceil(w / 32) * math.ceil(h / 32)
    self.proj = nn.Sequential(
      nn.Conv2d(512, 64, 1), nn.Flatten(), nn.Linear(64 * cells, out), nn.LayerNorm(out)
    )
    self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1))
    self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.elu(self.proj(self.trunk((x - self.mean) / self.std)))


def mlp(*dims: int) -> nn.Sequential:
  layers: list[nn.Module] = []
  for a, b in zip(dims[:-1], dims[1:], strict=True):
    layers += [nn.Linear(a, b), nn.ELU()]
  return nn.Sequential(*layers[:-1])


class Student(nn.Module):
  """past: how many decisions it remembers."""

  def __init__(self, past: int = 0, out: int = 256) -> None:
    super().__init__()
    self.eyes = nn.ModuleDict({c: Eye(w, h, out) for c, (w, h) in SIZES.items()})
    self.past, self.senses = past, out * len(SIZES) + 12
    self.recall = nn.GRU(self.senses, out, batch_first=True) if past else None
    self.head = mlp(self.senses + (out if past else 0), 512, 512, 512, 512, 6)
    self.locate = mlp(
      out * len(SIZES), 256, 128, 9
    )  # where_they_are, to train the eyes

  def sense(
    self, images: dict[str, torch.Tensor], joints: torch.Tensor
  ) -> torch.Tensor:
    """(B, senses): what it keeps of a decision, its eyes' numbers and `joints`."""
    return torch.cat([*(self.eyes[c](images[c]) for c in SIZES), joints], dim=-1)

  def heads(
    self, images: dict[str, torch.Tensor], joints: torch.Tensor, past: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(actions, where_they_are, sense). past: its (B, past, senses) last ones, as
    remember() keeps them."""
    now = self.sense(images, joints)
    x = now
    if self.recall is not None:
      line = torch.cat([past.float(), now[:, None].float()], dim=1)
      x = torch.cat([now, self.recall(line)[1][0]], dim=-1)
    return self.head(x), self.locate(now[:, :-12]), now

  def forward(
    self,
    front: torch.Tensor,
    grip: torch.Tensor,
    joints: torch.Tensor,
    past: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 (B, H, W, 3) pictures, `joints` (B, 12) and past -> actions (B, 6), sense."""
    act, _, now = self.heads(to_float({"front": front, "grip": grip}), joints, past)
    return act, now


def remember(past: torch.Tensor, now: torch.Tensor) -> torch.Tensor:
  """past with `now` as its latest, the oldest gone. An episode starts with zeros."""
  return torch.cat([past, now[:, None].to(past.dtype)], dim=1)[:, 1:]


def load_student(checkpoint: Path, device: str = "cpu") -> tuple[Student, dict]:
  state = torch.load(checkpoint, map_location=device)
  student = Student(state.get("past", 0)).to(device)
  student.load_state_dict(state["model"])
  return student.eval(), state


def to_float(images: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
  return {
    c: x.permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last) / 255
    for c, x in images.items()
  }


def own_senses(obs) -> torch.Tensor:
  """(envs, 12): the joint readings from the rest pose (rad), and the last action. Both are
  the teacher's, reading noise included; past LIMIT an action is only the same move."""
  a = obs["actor"]
  return torch.cat([a[:, :6], a[:, -6:].clamp(-LIMIT, LIMIT)], dim=-1)


class OnRobot(nn.Module):
  """The student as a robot calls it (scripts/openpi/student_policy.py): with the joints'
  angles (rad) and its last action, which own_senses has from the env."""

  def __init__(self, student: Student, rest: list[float]) -> None:
    super().__init__()
    self.student = student
    self.register_buffer("rest", torch.tensor(rest))

  def forward(
    self,
    front: torch.Tensor,
    grip: torch.Tensor,
    q: torch.Tensor,
    last: torch.Tensor,
    past: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    joints = torch.cat([q - self.rest, last.clamp(-LIMIT, LIMIT)], dim=-1)
    act, now = self.student(front, grip, joints, past)
    return act, remember(past, now)


def export(checkpoint: Path) -> Path:
  """<checkpoint>.ts: the student for a robot's CPU, with its contract.json inside."""
  student = load_student(checkpoint)[0]
  action = student_env_cfg(1).actions["joint_pos"]
  c = contract(SIZES, action.scale, frames=action.frames, last_action=True)
  c["past"] = [student.past, student.senses]
  images = [torch.zeros(1, h, w, 3, dtype=torch.uint8) for w, h in SIZES.values()]
  example = (*images, *torch.zeros(2, 1, 6), torch.zeros(1, *c["past"]))
  ts = torch.jit.trace(OnRobot(student, c["rest"]).eval(), example)
  out = checkpoint.with_suffix(".ts")
  torch.jit.save(ts, str(out), _extra_files={"contract.json": json.dumps(c)})
  return out


# --- training -------------------------------------------------------------------------


def sheet(images: dict[str, torch.Tensor], path: Path, n: int = 8) -> None:
  """The first n envs: the pictures as drawn, and as the student trains on them."""
  rows = []
  for c, x in to_float({c: v[:n] for c, v in images.items()}).items():
    rows += [torch.cat(list(y), dim=2) for y in (x, augment(x))]
    if c == "grip":  # as wide as the front row
      size = (
        round(rows[-1].shape[1] * rows[0].shape[2] / rows[-1].shape[2]),
        rows[0].shape[2],
      )
      rows[-2:] = [F.interpolate(y[None], size)[0] for y in rows[-2:]]
  img = (255 * torch.cat(rows, dim=1)).byte().permute(1, 2, 0).cpu().numpy()
  Image.fromarray(img).save(path)


def main() -> int:
  p = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  p.add_argument("--teacher", required=True, type=Path, help="an -Sgs checkpoint")
  p.add_argument("--out", required=True, type=Path, help="a new directory")
  p.add_argument("--decisions", type=float, default=10e6, help="how many to train on")
  p.add_argument("--envs", type=int, default=1024)
  p.add_argument("--workers", type=int, default=8, help="processes that draw pictures")
  p.add_argument("--batch", type=int, default=256)
  p.add_argument(
    "--reuse", type=float, default=2.0, help="times a decision is trained on"
  )
  p.add_argument(
    "--memory", type=int, default=32, help="decisions per env in the buffer"
  )
  p.add_argument(
    "--past", type=int, default=0, help="decisions the student remembers; 30: 3 s"
  )
  p.add_argument("--lr", type=float, default=1e-4)
  p.add_argument("--plain", action="store_true", help="no variation, to test the code")
  p.add_argument("--resume", type=Path, help="a student.pt of a run that stopped")
  p.add_argument("--seed", type=int, default=0)
  p.add_argument("--device", default="cuda:0")
  a = p.parse_args()
  torch.manual_seed(a.seed)
  torch.backends.cudnn.benchmark = True
  dev, n, vary = a.device, a.envs, not a.plain
  a.out.mkdir(parents=True, exist_ok=a.resume is not None)
  (a.out / "args.json").write_text(json.dumps(vars(a), default=str, indent=2))

  env = ManagerBasedRlEnv(cfg=student_env_cfg(n, vary), device=dev)
  vec = RslRlVecEnvWrapper(env)
  teacher = load_teacher(vec, a.teacher, dev)
  pictures = Pictures(env, a.workers, vary)

  student = Student(a.past).to(dev, memory_format=torch.channels_last)
  weights = torch.hub.load_state_dict_from_url(RESNET18, map_location=dev)
  for eye in student.eyes.values():
    eye.trunk.load_state_dict({k: v for k, v in weights.items() if k[:2] != "fc"})
  opt = torch.optim.AdamW(student.parameters(), a.lr, weight_decay=1e-4, fused=True)
  total = int(a.decisions) // n
  sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, a.lr / 20)
  first = 0
  if a.resume:
    state = torch.load(a.resume, map_location=dev)
    student.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    sched.load_state_dict(state["sched"])
    first = state["iteration"]
  wandb.init(project="mjlab", name=a.out.name, dir=a.out, config=vars(a))

  # who drives which env: the student alone, never trained on; the student; the teacher
  apart, half = n // 16, (n + n // 16) // 2
  pools = {
    "alone": slice(0, apart),
    "driving": slice(apart, half),
    "teacher": slice(half, n),
  }
  trained = n - apart
  buf = {
    c: torch.empty((a.memory, trained, h, w, 3), dtype=torch.uint8, device=dev)
    for c, (w, h) in SIZES.items()
  }
  for k, d in (("joints", 12), ("label", 6), ("std", 6), ("where", 9)):
    buf[k] = torch.empty((a.memory, trained, d), device=dev)
  past = torch.zeros((n, a.past, student.senses), dtype=torch.half, device=dev)
  buf["past"] = torch.empty(
    (a.memory, *past[apart:].shape), dtype=past.dtype, device=dev
  )
  rest = ("head.", "recall.")
  steady = [p for k, p in student.named_parameters() if k.startswith(rest)]

  see, distort = torch.compile(student.heads), torch.compile(augment)

  def update(filled: int) -> dict[str, torch.Tensor]:
    i = torch.randint(filled * trained, (a.batch,), device=dev)
    b = {k: x.flatten(0, 1)[i] for k, x in buf.items()}
    images = to_float({c: b[c] for c in SIZES})
    if vary:
      images = {c: distort(x) for c, x in images.items()}
    with torch.autocast("cuda", torch.bfloat16):
      act, where, _ = see(images, b["joints"], b["past"])
    # UWLab's: an error counts by how sure the teacher is there
    acting = ((act.float() - b["label"]) / b["std"]).square().sum(-1).sqrt().mean()
    locating = F.mse_loss(where.float(), b["where"])
    opt.zero_grad(set_to_none=True)
    (acting + locating).backward()
    grads = [p.grad for p in student.parameters() if p.grad is not None]
    if not nn.utils.get_total_norm(grads).isfinite():
      # One such step makes every weight NaN: it ended a run at 7.7M decisions.
      fine = {k: bool(x.isfinite().all()) for k, x in b.items()}
      print(f"[skipped a step] {acting=} {locating=} finite: {fine}", flush=True)
      return {}
    nn.utils.clip_grad_norm_(steady, 1.0)
    opt.step()
    return {"loss/act": acting.detach(), "loss/locate": locating.detach()}

  finished = env.termination_manager.get_term_cfg("success").func
  starts = env.event_manager.get_term_cfg("start").func
  families = starts.bank.tag_names
  won = {k: deque(maxlen=500) for k in (*pools, *(f"alone/{f}" for f in families))}
  obs, _ = vec.reset()
  new = torch.ones(n, dtype=torch.bool, device=dev)
  updates = max(1, round(a.reuse * trained / a.batch))
  t0, log = time.time(), {}
  student.train()
  for it in range(first, total):
    pictures.start(new)
    filled = min(it - first, a.memory)
    for _ in range(updates if filled else 0):
      log.update(update(filled))
    sched.step()
    images = pictures.wait()
    if it == first:
      sheet(images, a.out / "samples.png")

    with torch.no_grad():
      obs = sane(obs)
      teacher(obs, stochastic_output=True)  # sets its mean and its noise here
      label, std = (
        teacher.output_mean.clamp(-LIMIT, LIMIT),
        teacher.output_std.clamp_min(0.1),
      )
      over = finished.since[:, None] > 0
      label, std = torch.where(over, 0.0, label), torch.where(over, 0.5, std)
      joints, where = own_senses(obs), where_they_are(env)
      past[new] = 0.0
      with torch.autocast("cuda", torch.bfloat16):
        mine, guess, _ = student.heads(
          to_float({c: x[:half] for c, x in images.items()}), joints[:half], past[:half]
        )
      act = label.clone()
      act[:half] = mine.float()
      act[pools["driving"]] += ACT_STD * torch.randn_like(act[pools["driving"]])
      at = (it - first) % a.memory
      for k, x in (
        *images.items(),
        ("joints", joints),
        ("label", label),
        ("std", std),
        ("where", where),
        ("past", past),
      ):
        buf[k][at] = x[apart:]
      if a.past:  # it remembers pictures as varied as those it trains on
        for some in torch.arange(n, device=dev).split(a.batch):
          x = to_float({c: x[some] for c, x in images.items()})
          x = {c: distort(v) for c, v in x.items()} if vary else x
          with torch.autocast("cuda", torch.bfloat16):
            now = student.sense(x, joints[some])
          past[some] = remember(past[some], now)
      off = (
        (guess.float() - where[:half])[pools["alone"]]
        .view(-1, 3, 3)
        .norm(dim=-1)
        .mean(0)
      )
      log.update(
        {
          f"alone/{k}_cm": 10 * x
          for k, x in zip(("cap", "cup", "cap_from_gripper"), off, strict=True)
        }
      )
      log["alone/action_error"] = (act - label)[pools["alone"]].abs().mean()

      slots = starts.slots.clone()
      obs, _, done, _ = vec.step(act)
      new = done.bool()
      success = env.termination_manager.get_term("success")
      for i in new.nonzero().flatten().tolist():
        pool = next(k for k, s in pools.items() if s.start <= i < s.stop)
        won[pool].append(float(success[i]))
        if pool == "alone":
          won[f"alone/{families[starts.bank.tags[slots[i]]]}"].append(float(success[i]))

    if (it + 1) % 50 == 0 or it + 1 == total:
      row = {k: round(float(v), 4) for k, v in log.items()}
      row |= {f"success/{k}": round(sum(w) / len(w), 3) for k, w in won.items() if w}
      row["decisions"], row["per_s"] = (
        (it + 1) * n,
        round((it + 1 - first) * n / (time.time() - t0)),
      )
      wandb.log(row, step=(it + 1) * n)
      print(json.dumps(row), flush=True)
    if (it + 1) % 500 == 0 or it + 1 == total:
      if not all(p.isfinite().all() for p in student.parameters()):
        raise RuntimeError("the student is NaN; student.pt is the last good one")
      state = {"model": student, "opt": opt, "sched": sched}
      state = {k: v.state_dict() for k, v in state.items()} | {
        "iteration": it + 1,
        "past": a.past,
      }
      torch.save(state, a.out / "student.tmp")
      (a.out / "student.tmp").rename(a.out / "student.pt")
  print(f"wrote {export(a.out / 'student.pt')}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
