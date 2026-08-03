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

"""Parameter-selection hook for PEFT-style finetuning of the PyTorch TabFM
(ttc diagscale fork addition, mirroring the tabpfn fork's finetuning/peft.py).

select_trainable() decides which parameters a finetuning optimizer sees;
everything else is frozen (requires_grad=False).

Modes:
    full       all parameters, requires_grad untouched (plain full finetuning)
    regex      parameters whose fully-qualified name matches cfg["pattern"]
    diagscale  inject a fresh per-(head,dim) multiplier 1+delta on the query of
               every MultiheadAttention whose MODULE name matches
               cfg["pattern"], then train ONLY the deltas. delta is
               zero-initialized so injection is behavior-preserving (the
               wrapped model reproduces the pretrained model exactly until
               training moves delta). The multiplier is applied to the final
               query right before SDPA (after RoPE / q-RMSNorm /
               per_dim_scale; SDPA runs at scale=1.0), so it is literally a
               learned diagonal similarity metric: q̃·k = qᵀ diag(1+δ) k.
    ia3        (IA)3 (Liu et al. 2022) baseline: 1+delta multipliers on keys /
               values (post key_ln) and/or the FFN intermediate activation,
               cfg["parts"] ⊆ {"k","v","ff"} (default all three). Same zero-init
               delta convention as diagscale so lr/wd sweeps are comparable;
               the k part is logit-equivalent to diagscale's q-side delta.

Useful patterns (module names of the released TabFM v1.0.0):
    "."                  all 42 attention modules (53,760 delta params)
    r"^col_embedder\\."   the FIRST column embedder only — the most upstream
                         attention that reads the training set (it embeds each
                         feature's distribution by attending over train rows);
                         6 modules, 1,536 delta params.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import torch

from tabfm.src.pytorch.model import MultiheadAttention, MultiheadAttentionBlock

logger = logging.getLogger(__name__)


def inject_diagscale(model: torch.nn.Module, pattern: str) -> int:
  """Register a zero-init diag_delta [nhead, hd] on every MultiheadAttention
  whose module name matches `pattern`. In-place; returns the number injected.

  delta is created float32 regardless of the backbone dtype (the forward casts
  1+delta to the compute dtype), so tiny optimizer updates are not lost to
  bf16 rounding. No RNG needed (deterministic zero-init).
  """
  rx = re.compile(pattern)
  targets = [(n, m) for n, m in model.named_modules()
             if isinstance(m, MultiheadAttention) and rx.search(n)]
  for name, mod in targets:
    if mod.diag_delta is not None:
      raise ValueError(f"diagscale already injected at {name!r}")
    ref = mod.per_dim_scale
    mod.diag_delta = torch.nn.Parameter(
        torch.zeros(mod.nhead, mod.hd, device=ref.device, dtype=torch.float32))
  return len(targets)


def inject_ia3(model: torch.nn.Module, pattern: str, parts: tuple = ("k", "v", "ff")) -> int:
  """(IA)3 (Liu et al. 2022) adapters as zero-init deltas: 1+delta multipliers on keys /
  values ([nhead, hd], applied post key_ln — the metric-exact analog of diag_delta on q)
  and/or the FFN intermediate activation ([dim_ff]). `pattern` matches module names;
  `parts` selects which of k / v / ff to inject. Returns the number of injected tensors.

  Zero-init deltas (rather than the paper's ones-init vectors) keep the multiplier
  identity at start AND give AdamW weight decay the correct prior (pull toward the
  pretrained model, not toward a zero function) — consistent with diagscale, so lr/wd
  sweeps are directly comparable across the two adapter families.
  """
  rx = re.compile(pattern)
  n = 0
  if "k" in parts or "v" in parts:
    for name, mod in model.named_modules():
      if isinstance(mod, MultiheadAttention) and rx.search(name):
        ref = mod.per_dim_scale
        if "k" in parts:
          if mod.ia3_delta_k is not None:
            raise ValueError(f"ia3 (k) already injected at {name!r}")
          mod.ia3_delta_k = torch.nn.Parameter(
              torch.zeros(mod.nhead, mod.hd, device=ref.device, dtype=torch.float32))
          n += 1
        if "v" in parts:
          if mod.ia3_delta_v is not None:
            raise ValueError(f"ia3 (v) already injected at {name!r}")
          mod.ia3_delta_v = torch.nn.Parameter(
              torch.zeros(mod.nhead, mod.hd, device=ref.device, dtype=torch.float32))
          n += 1
  if "ff" in parts:
    for name, mod in model.named_modules():
      if isinstance(mod, MultiheadAttentionBlock) and rx.search(name):
        if mod.ia3_delta_ff is not None:
          raise ValueError(f"ia3 (ff) already injected at {name!r}")
        ref = mod.linear2.weight
        mod.ia3_delta_ff = torch.nn.Parameter(
            torch.zeros(mod.linear2.in_features, device=ref.device, dtype=torch.float32))
        n += 1
  return n


def inject_temp(model: torch.nn.Module, pattern: str) -> int:
  """Register a zero-init temp_delta [nhead, 1] on every MultiheadAttention whose module
  name matches `pattern`. Broadcasting over hd makes 1+temp a per-HEAD SCALAR query
  multiplier = a uniform per-head attention-logit temperature (the rank-1 special case of
  diag_delta). float32 (forward casts), zero-init no-op. Returns the number injected."""
  rx = re.compile(pattern)
  targets = [(n, m) for n, m in model.named_modules()
             if isinstance(m, MultiheadAttention) and rx.search(n)]
  for name, mod in targets:
    if mod.temp_delta is not None:
      raise ValueError(f"temp already injected at {name!r}")
    ref = mod.per_dim_scale
    mod.temp_delta = torch.nn.Parameter(
        torch.zeros(mod.nhead, 1, device=ref.device, dtype=torch.float32))
  return len(targets)


def select_trainable(
    model: torch.nn.Module,
    mode: str = "full",
    **cfg: Any,
) -> list[torch.nn.Parameter]:
  """Freeze/unfreeze `model`'s parameters per `mode`; return the trainables."""
  named = list(model.named_parameters())
  n_total = sum(p.numel() for _, p in named)

  if mode == "full":
    selected = [p for _, p in named]  # requires_grad untouched
  elif mode == "diagscale":
    n_injected = inject_diagscale(model, pattern=cfg["pattern"])
    if n_injected == 0:
      raise ValueError(
          f"finetune_mode='diagscale' (cfg={cfg}) matched 0 MultiheadAttention modules")
    selected = []
    for name, param in model.named_parameters():  # re-enumerate: deltas now exist
      train = name.endswith(".diag_delta")
      param.requires_grad_(train)
      if train:
        selected.append(param)
    if not selected:
      raise ValueError(
          f"finetune_mode='diagscale' injected {n_injected} module(s) but selected 0 params")
    logger.info("finetune_mode=diagscale: injected %d attention module(s)", n_injected)
  elif mode == "temp":
    n_injected = inject_temp(model, pattern=cfg["pattern"])
    if n_injected == 0:
      raise ValueError(f"finetune_mode='temp' (cfg={cfg}) matched 0 MultiheadAttention modules")
    selected = []
    for name, param in model.named_parameters():  # re-enumerate: temps now exist
      train = name.endswith(".temp_delta")
      param.requires_grad_(train)
      if train:
        selected.append(param)
    if not selected:
      raise ValueError(f"finetune_mode='temp' injected {n_injected} module(s) but selected 0 params")
    logger.info("finetune_mode=temp: injected %d per-head scalar temperature(s)", n_injected)
  elif mode == "temp_diag":
    n_t = inject_temp(model, pattern=cfg["pattern"])
    n_d = inject_diagscale(model, pattern=cfg["pattern"])
    if n_t == 0 or n_d == 0:
      raise ValueError(f"finetune_mode='temp_diag' (cfg={cfg}) matched 0 modules (temp={n_t}, diag={n_d})")
    selected = []
    for name, param in model.named_parameters():
      train = name.endswith(".temp_delta") or name.endswith(".diag_delta")
      param.requires_grad_(train)
      if train:
        selected.append(param)
    if not selected:
      raise ValueError("finetune_mode='temp_diag' injected but selected 0 params")
    logger.info("finetune_mode=temp_diag: injected temp+diag on %d module(s)", n_t)
  elif mode == "diag_vff":
    n_d = inject_diagscale(model, pattern=cfg["pattern"])
    n_i = inject_ia3(model, pattern=cfg["pattern"], parts=("v", "ff"))
    if n_d == 0 or n_i == 0:
      raise ValueError(f"finetune_mode='diag_vff' (cfg={cfg}) matched 0 modules (diag={n_d}, ia3={n_i})")
    selected = []
    for name, param in model.named_parameters():
      train = (name.endswith(".diag_delta") or name.endswith(".ia3_delta_v")
               or name.endswith(".ia3_delta_ff"))
      param.requires_grad_(train)
      if train:
        selected.append(param)
    if not selected:
      raise ValueError("finetune_mode='diag_vff' injected but selected 0 params")
    logger.info("finetune_mode=diag_vff: injected diag(q)+v+ff (%d attn, %d ia3 tensors)", n_d, n_i)
  elif mode == "ia3":
    parts = tuple(cfg.get("parts", ("k", "v", "ff")))
    n_injected = inject_ia3(model, pattern=cfg.get("pattern", "."), parts=parts)
    if n_injected == 0:
      raise ValueError(f"finetune_mode='ia3' (cfg={cfg}) matched 0 modules")
    selected = []
    for name, param in model.named_parameters():  # re-enumerate: deltas now exist
      train = any(name.endswith(f".ia3_delta_{p}") for p in ("k", "v", "ff"))
      param.requires_grad_(train)
      if train:
        selected.append(param)
    if not selected:
      raise ValueError(f"finetune_mode='ia3' injected {n_injected} tensor(s) but selected 0 params")
    logger.info("finetune_mode=ia3: injected %d tensor(s) (parts=%s)", n_injected, parts)
  elif mode == "regex":
    rx = re.compile(cfg["pattern"])
    selected = []
    for name, param in named:
      train = rx.search(name) is not None
      param.requires_grad_(train)
      if train:
        selected.append(param)
    if not selected:
      raise ValueError(f"finetune_mode='regex' (cfg={cfg}) selected 0 parameters")
  else:
    raise ValueError(f"unknown finetune_mode {mode!r} "
                     "(full | regex | diagscale | ia3 | temp | temp_diag | diag_vff)")

  n_selected = sum(p.numel() for p in selected)
  msg = (f"finetune_mode={mode}: trainable {n_selected:,} / {n_total:,} params "
         f"({100 * n_selected / n_total:.4f}%)")
  logger.info(msg)
  print(f"[tabfm.pytorch.peft] {msg}", flush=True)  # visibility in job logs
  return selected
