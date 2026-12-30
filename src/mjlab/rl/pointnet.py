"""A PointNet-encoder model for rsl_rl: point-cloud groups next to flat ones.

Like ``rsl_rl.models.CNNModel`` for images: every observation group of shape (B, P, C)
goes through its own PointNet (one MLP shared by all points, then a max over points),
and the pooled latents join the (normalized) flat groups at the MLP's input. Its
``cnn_cfg`` is the encoder's config, ``{"dims": (64, 128, 256)}``, so the runner's
existing key carries it.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from rsl_rl.models.mlp_model import MLPModel
from tensordict import TensorDict
from torch.utils.checkpoint import checkpoint


class PointNet(nn.Module):
  """(B, P, C) -> (B, dims[-1]): a per-point MLP, then the max over the points.

  It takes CHUNK clouds at a time and computes each chunk again for its gradient, instead of
  keeping every point's activations: the same result in a fraction of the memory (32768
  clouds of 192 points: 17 GB kept whole)."""

  CHUNK = 4096

  def __init__(self, in_channels: int, dims: tuple[int, ...] = (64, 128, 256)) -> None:
    super().__init__()
    layers: list[nn.Module] = []
    for d in dims:
      layers += [nn.Linear(in_channels, d), nn.ELU()]
      in_channels = d
    self.mlp = nn.Sequential(*layers)
    self.output_dim = in_channels

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if not torch.is_grad_enabled():
      return torch.cat([self._encode(c) for c in x.split(self.CHUNK)])
    return torch.cat(
      [checkpoint(self._encode, c, use_reentrant=False) for c in x.split(self.CHUNK)]
    )

  def _encode(self, x: torch.Tensor) -> torch.Tensor:
    return self.mlp(x).amax(dim=-2)


class PointNetModel(MLPModel):
  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict[str, Any] | None = None,
    cnn_cfg: dict[str, Any] | None = None,
  ) -> None:
    self._get_obs_dim(obs, obs_groups, obs_set)  # sets the point groups
    dims = tuple((cnn_cfg or {}).get("dims", (64, 128, 256)))
    nets = {
      g: PointNet(c, dims)
      for g, c in zip(self.pc_groups, self.pc_channels, strict=True)
    }
    self.pc_latent_dim = sum(n.output_dim for n in nets.values())
    super().__init__(
      obs,
      obs_groups,
      obs_set,
      output_dim,
      hidden_dims,
      activation,
      obs_normalization,
      distribution_cfg,
    )
    self.pointnets = nn.ModuleDict(nets)

  def get_latent(
    self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state=None
  ) -> torch.Tensor:
    pc = [self.pointnets[g](obs[g]) for g in self.pc_groups]
    if not self.obs_groups:
      return torch.cat(pc, dim=-1)
    return torch.cat([super().get_latent(obs), *pc], dim=-1)

  def _get_obs_dim(
    self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str
  ) -> tuple[list[str], int]:
    flat, flat_dim, self.pc_groups, self.pc_channels = [], 0, [], []
    for g in obs_groups[obs_set]:
      shape = obs[g].shape
      if len(shape) == 3:  # B, P, C
        self.pc_groups.append(g)
        self.pc_channels.append(int(shape[-1]))
      elif len(shape) == 2:
        flat.append(g)
        flat_dim += int(shape[-1])
      else:
        raise ValueError(f"Invalid observation shape for {g}: {tuple(shape)}")
    if not self.pc_groups:
      raise ValueError("No (B, P, C) point groups: use MLPModel instead.")
    return flat, flat_dim

  def _get_latent_dim(self) -> int:
    return self.obs_dim + self.pc_latent_dim
