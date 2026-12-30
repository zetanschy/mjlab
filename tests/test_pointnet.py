"""The PointNet encoder takes its batch in chunks: same output, same gradients."""

import torch

from mjlab.rl.pointnet import PointNet


def test_chunks_change_neither_the_output_nor_the_gradients(monkeypatch) -> None:
  torch.manual_seed(0)
  net, x = PointNet(4, (8, 16)), torch.randn(10, 5, 4)
  whole = net._encode(x)
  grads = torch.autograd.grad(whole.square().sum(), list(net.parameters()))
  monkeypatch.setattr(PointNet, "CHUNK", 3)
  chunked = net(x)
  assert torch.allclose(chunked, whole)
  for a, b in zip(
    torch.autograd.grad(chunked.square().sum(), list(net.parameters())),
    grads,
    strict=True,
  ):
    assert torch.allclose(a, b, atol=1e-5)
  with torch.no_grad():
    assert torch.allclose(net(x), whole)
