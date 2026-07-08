# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import unittest

import torch

from tabfm.src.pytorch import peft
from tabfm.src.pytorch.model import MultiheadAttention, TabFM


def _tiny_model(seed=0):
  torch.manual_seed(seed)
  m = TabFM(
      embed_dim=16, max_classes=10, col_num_blocks=2, col_nhead=2,
      col_num_inds=8, row_num_blocks=2, row_nhead=2, row_num_cls=4,
      icl_num_blocks=2, icl_nhead=2, ff_factor=2, feature_group_size=3,
      is_classifier=True)
  # The released checkpoints have non-trivial weights; randomize the zeros-init
  # params so the identity test is not trivially passing on zero activations.
  with torch.no_grad():
    for p in m.parameters():
      if (p == 0).all():
        p.normal_(0, 0.02)
  m.eval()
  return m


def _dummy_batch(seed=0):
  g = torch.Generator().manual_seed(seed)
  x = torch.randn(2, 6, 5, generator=g)
  y = torch.randint(0, 3, (2, 6), generator=g)
  train_size = torch.tensor([4, 4])
  return x, y, train_size


class PeftTest(unittest.TestCase):

  def test_injection_is_identity_at_init(self):
    """Zero-init delta must not change the forward output at all."""
    m = _tiny_model()
    x, y, train_size = _dummy_batch()
    with torch.no_grad():
      before = m(x, y, train_size)
    n = peft.inject_diagscale(m, pattern=".")
    self.assertGreater(n, 0)
    with torch.no_grad():
      after = m(x, y, train_size)
    torch.testing.assert_close(before, after, rtol=0, atol=0)

  def test_select_trainable_diagscale_only_deltas(self):
    m = _tiny_model()
    n_attn = sum(1 for _, mod in m.named_modules()
                 if isinstance(mod, MultiheadAttention))
    selected = peft.select_trainable(m, mode="diagscale", pattern=".")
    self.assertEqual(len(selected), n_attn)
    for name, p in m.named_parameters():
      self.assertEqual(p.requires_grad, name.endswith(".diag_delta"), name)
    n_expected = sum(mod.nhead * mod.hd for _, mod in m.named_modules()
                     if isinstance(mod, MultiheadAttention))
    self.assertEqual(sum(p.numel() for p in selected), n_expected)

  def test_scoped_pattern_matches_subset(self):
    m = _tiny_model()
    n = peft.inject_diagscale(m, pattern=r"^col_embedder\.")
    # col_embedder: col_num_blocks x (mab1, mab2) = 4 attention modules.
    self.assertEqual(n, 4)
    injected = [name for name, _ in m.named_parameters()
                if name.endswith(".diag_delta")]
    self.assertEqual(len(injected), 4)
    for name in injected:
      self.assertTrue(name.startswith("col_embedder."), name)

  def test_gradient_flows_to_delta_and_moves_output(self):
    m = _tiny_model()
    selected = peft.select_trainable(m, mode="diagscale", pattern=".")
    x, y, train_size = _dummy_batch()
    out = m(x, y, train_size)
    loss = out.square().mean()
    loss.backward()
    grads = [p.grad for p in selected]
    self.assertTrue(all(g is not None for g in grads))
    self.assertTrue(any(g.abs().sum() > 0 for g in grads))
    # A non-zero delta must change the output (the multiplier is live).
    with torch.no_grad():
      before = m(x, y, train_size)
      for p in selected:
        p.add_(0.05)
      after = m(x, y, train_size)
    self.assertGreater((before - after).abs().max().item(), 0)

  def test_full_mode_untouched(self):
    m = _tiny_model()
    selected = peft.select_trainable(m, mode="full")
    self.assertEqual(len(selected), len(list(m.parameters())))
    self.assertTrue(all(p.requires_grad for p in m.parameters()))

  def test_double_injection_raises(self):
    m = _tiny_model()
    peft.inject_diagscale(m, pattern=".")
    with self.assertRaises(ValueError):
      peft.inject_diagscale(m, pattern=".")

  def test_ia3_identity_and_selection(self):
    m = _tiny_model()
    x, y, train_size = _dummy_batch()
    with torch.no_grad():
      before = m(x, y, train_size)
    selected = peft.select_trainable(m, mode="ia3", pattern=".", parts=("k", "v", "ff"))
    with torch.no_grad():
      after = m(x, y, train_size)
    torch.testing.assert_close(before, after, rtol=0, atol=0)
    n_attn = sum(1 for _, mod in m.named_modules() if isinstance(mod, MultiheadAttention))
    # k + v per attention, ff per block (blocks == attentions in this model: every
    # MultiheadAttentionBlock owns exactly one MultiheadAttention).
    self.assertEqual(len(selected), 3 * n_attn)
    for name, p in m.named_parameters():
      is_ia3 = name.rsplit(".", 1)[-1] in ("ia3_delta_k", "ia3_delta_v", "ia3_delta_ff")
      self.assertEqual(p.requires_grad, is_ia3, name)

  def test_ia3_parts_subset_and_gradients(self):
    m = _tiny_model()
    selected = peft.select_trainable(m, mode="ia3", pattern=".", parts=("k", "v"))
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    self.assertTrue(all(n.endswith((".ia3_delta_k", ".ia3_delta_v")) for n in names))
    self.assertFalse(any(n.endswith(".ia3_delta_ff") for n in names))
    x, y, train_size = _dummy_batch()
    out = m(x, y, train_size)
    out.square().mean().backward()
    self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in selected))

  def test_state_dict_roundtrip_before_injection(self):
    """Checkpoint loading (strict) must be unaffected when nothing is injected."""
    m1, m2 = _tiny_model(seed=1), _tiny_model(seed=2)
    m2.load_state_dict(m1.state_dict(), strict=True)
    x, y, train_size = _dummy_batch()
    with torch.no_grad():
      torch.testing.assert_close(m1(x, y, train_size), m2(x, y, train_size))


if __name__ == "__main__":
  unittest.main()
