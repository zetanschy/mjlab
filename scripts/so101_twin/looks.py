"""The pictures the camera student trains on: the twin's, with the wide variation real ones need.

OmniReset (arXiv 2603.15789, Table 2) gives every surface a random texture or a random colour.
Here each thing keeps its measured look half of the time and gets a random one the other half:
  table   its own print, brighter, darker or tinted; or one of TEXTURES random ones; its gloss
  arm     from white to cream; or any colour. The black servos, from black to grey
  grip camera  its box and holder from black to white, and often a small light on its back:
         the real one has one, and it alone moved the cap 4 cm in what student2 saw
  cables  up to CABLES loops of any colour on the upper and lower arm. The real arm has them,
          the twin does not
  cap, cup   any teal, any red, the cup's inside from grey to white
with live/dr.py's lights and camera mounts on top. student1, which never saw another table,
arm or cable, read the cap's place 5 mm off in real pictures and 2 mm in the twin's.
"""

from __future__ import annotations

import colorsys

import mujoco
import numpy as np
from collect import TwinRenderer
from PIL import Image

TEXTURES, CABLES = 24, 4
LINKS = ("robot/upper_arm", "robot/lower_arm")  # both run along their own -x, 0.12 m


def random_texture(rng: np.random.Generator, size: int = 256) -> np.ndarray:
  """(size, size, 3) uint8: a colour with stains, grain or stripes of random coarseness."""
  img = np.zeros((size, size, 3)) + rng.random(3)
  for _ in range(3):
    h, w = 2 ** rng.integers(1, 8, 2)
    grid = rng.normal(size=(h, w, 1)) + 0.5 * rng.normal(size=(h, w, 3))
    layer = [
      Image.fromarray(grid[..., k].astype(np.float32)).resize((size, size), 3)
      for k in range(3)
    ]
    img += rng.uniform(0, 0.15) * np.stack(layer, -1)
  return (255 * img.clip(0, 1)).astype(np.uint8)


def _hsv(rng: np.random.Generator, hue, sat, val) -> list[float]:
  return list(
    colorsys.hsv_to_rgb(rng.uniform(*hue) % 1, rng.uniform(*sat), rng.uniform(*val))
  )


def _loop(rng: np.random.Generator) -> np.ndarray:
  """(9, 3): a cable on a link, in the link's frame, bulging sideways and up or down."""
  t = np.linspace(0, 1, 9)[:, None]
  a, b = np.array([rng.uniform(-0.15, 0.0, 2), rng.uniform(-0.03, 0.03, 2)]).T
  side = rng.choice([-1, 1])
  ends = [np.array([x, y, side * 0.02]) for x, y in (a, b)]
  bulge = np.array([0.0, rng.uniform(-0.03, 0.03), side * rng.uniform(0.0, 0.08)])
  return ends[0] * (1 - t) + ends[1] * t + np.sin(np.pi * t) * bulge


class LooksRenderer(TwinRenderer):
  def extend(self, spec: mujoco.MjSpec) -> None:
    rng = np.random.default_rng(0)
    for k in range(TEXTURES):
      name, img = f"looks/{k}", random_texture(rng)
      tex = spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D)
      tex.height, tex.width, tex.nchannel = img.shape
      tex.data = img.tobytes()
      mat = spec.add_material(name=name)
      mat.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = name

  def __init__(self, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    m = self.model
    self.liner = m.geom("mug/mug_liner_vis").id
    self.links = [m.body(b).id for b in LINKS]
    self.servos = [
      i
      for i in range(m.ngeom)
      if m.geom(i).name == "" and np.allclose(m.geom_rgba[i, :3], 0.05, atol=1e-3)
    ]
    self.box, self.holder = (
      m.geom(f"robot/{k}_visual").id for k in ("kwc500", "klip_support")
    )
    for k in ("geom_matid", "mat_specular", "mat_shininess", "mat_texrepeat"):
      self.nom[k] = getattr(m, k).copy()
    self.cables: list[dict] = []
    self.lamp: dict | None = None

  def draw(self, rng: np.random.Generator) -> dict:
    v = super().draw(rng)
    own = rng.random(3) < 0.5  # table, arm, cap and cup: their measured look, nearly
    v["table"] = None if own[0] else int(rng.integers(TEXTURES))
    v["table_rgb"] = rng.uniform(0.4, 1.6) * rng.uniform(0.75, 1.25, 3)
    v["table_repeat"] = rng.uniform(0.7, 5.0)
    v["table_gloss"] = rng.random(2) * (rng.random() < 0.5)
    warm = ((0.08, 0.2), (0.0, 0.25), (0.65, 1.0))
    v["arm_rgb"] = _hsv(rng, *(warm if own[1] else ((0, 1), (0, 1), (0.1, 1.0))))
    v["servo_rgb"] = [rng.uniform(0.0, 0.25)] * 3
    if not own[2]:
      v["cap_rgb"] = _hsv(rng, (0.45, 0.54), (0.25, 0.95), (0.35, 0.95))
      v["cup_rgb"] = _hsv(rng, (-0.03, 0.04), (0.6, 1.0), (0.3, 0.95))
    v["liner_rgb"] = _hsv(rng, (0, 1), (0.0, 0.1), (0.5, 1.3))
    v["box_rgb"], v["holder_rgb"] = ([rng.uniform(0.0, x)] * 3 for x in (0.5, 0.9))
    v["lamp"] = None
    if rng.random() < 0.7:
      v["lamp"] = {  # behind the lens, in the camera's own frame
        "at": [*rng.uniform(-0.012, 0.012, 2), rng.uniform(0.012, 0.03)],
        "radius": rng.uniform(0.001, 0.004),
        "rgb": _hsv(rng, (0, 1), (0.0, 0.6), (0.5, 1.0)),
      }
    v["cables"] = [
      {
        "link": int(rng.integers(len(LINKS))),
        "points": _loop(rng),
        "radius": rng.uniform(0.0008, 0.003),
        "rgb": _hsv(rng, (0, 1), (0, rng.choice([0.2, 1.0])), (0.05, 1.0)),
      }
      for _ in range(rng.integers(CABLES + 1))
    ]
    return v

  def look(self, v: dict) -> None:
    super().look(v)
    m = self.model
    if v["table"] is not None:
      mat = m.material(f"looks/{v['table']}").id
      m.geom_matid[self.table], m.mat_texrepeat[mat] = mat, v["table_repeat"]
    m.geom_rgba[self.table, :3] = v["table_rgb"]
    mat = m.geom_matid[self.table]
    m.mat_specular[mat], m.mat_shininess[mat] = v["table_gloss"]
    m.geom_rgba[self.arm, :3], m.geom_rgba[self.servos, :3] = (
      v["arm_rgb"],
      v["servo_rgb"],
    )
    m.geom_rgba[self.liner, :3] = v["liner_rgb"]
    m.geom_rgba[self.box, :3] = v["box_rgb"]
    m.geom_rgba[self.holder, :3] = v["holder_rgb"]
    if "cup_rgb" in v:
      m.geom_rgba[self.mug, :3] = v["cup_rgb"]
    self.cables, self.lamp = v["cables"], v["lamp"]

  def decorate(self, scene: mujoco.MjvScene) -> None:
    if self.lamp:
      cam, g = self.cams["grip"], scene.geoms[scene.ngeom]
      at = self.data.cam_xmat[cam].reshape(3, 3) @ self.lamp["at"]
      size = np.full(3, self.lamp["radius"])
      rgba = np.array([*self.lamp["rgb"], 1.0], np.float32)
      at, sphere = at + self.data.cam_xpos[cam], mujoco.mjtGeom.mjGEOM_SPHERE
      mujoco.mjv_initGeom(g, sphere, size, at, np.eye(3).ravel(), rgba)
      g.emission = 1.0
      scene.ngeom += 1
    for c in self.cables:
      body = self.links[c["link"]]
      r, p = self.data.xmat[body].reshape(3, 3), self.data.xpos[body]
      points, rgba = c["points"] @ r.T + p, np.array([*c["rgb"], 1.0], np.float32)
      for a, b in zip(points[:-1], points[1:], strict=True):
        g, capsule = scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_CAPSULE
        mujoco.mjv_initGeom(
          g, capsule, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba
        )
        mujoco.mjv_connector(g, capsule, c["radius"], a, b)
        scene.ngeom += 1
