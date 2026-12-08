"""The pieces of DiLoCo that are pure functions, so they can be tested without workers.

DiLoCo (Douillard et al. 2023) runs H *inner* optimizer steps on every worker with no
communication. Then each worker computes its **pseudo-gradient**

    Δᵢ = θ_global − θᵢ          (how far its replica moved, with the sign of a gradient)

The workers average Δ with one all-reduce and apply an **outer** optimizer step to the
global parameters, Nesterov momentum SGD in the paper:

    m ← μ m + Δ̄,     θ_global ← θ_global − η (Δ̄ + μ m)

Every replica then restarts from θ_global. Inner optimizer states (AdamW moments) stay
local and are never communicated.

Two special cases fall out of the formula:

* η = 1, μ = 0 gives θ_global = mean(θᵢ). That is plain parameter averaging, Local SGD /
  FedAvg.
* H = 1 with plain-SGD inner steps gives mean(θᵢ) = θ − lr · mean(gᵢ), which is
  synchronous data parallelism exactly. The tests check both.

**Streaming DiLoCo** (Douillard et al. 2025) splits the parameters into F fragments and
syncs fragment f at steps offset by f·H/F. Every fragment still syncs once per H steps,
but the peak message is 1/F of the model, and communication can overlap with compute.
**Outer quantization** sends Δᵢ at b bits per element instead of 32.
"""

from __future__ import annotations

import torch


def fragments(sizes: list[int], F: int) -> list[list[int]]:
    """Split tensors (given by their sizes, in model order) into F contiguous groups of
    roughly equal total size. Contiguous groups follow the layer structure, as in the
    paper. Every tensor lands in exactly one group."""
    total = sum(sizes)
    groups: list[list[int]] = [[] for _ in range(F)]
    acc = 0
    for i, n in enumerate(sizes):
        g = min(F - 1, int(F * (acc + n / 2) / total))
        groups[g].append(i)
        acc += n
    return groups


def sync_due(step: int, H: int, F: int, f: int) -> bool:
    """Does fragment f sync after inner step ``step`` (1-based)? Fragment f's syncs fall
    on steps ≡ f·H/F (mod H), the first one at step f·H/F, or at H for f = 0."""
    off = (f * H) // F
    return step >= max(off, 1) and (step - off) % H == 0 and (off > 0 or step >= H)


def quantize(t: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric uniform quantization to ``bits`` bits with one fp32 abs-max scale per
    tensor, round to nearest. Returns the dequantized tensor (what the receiver sees)."""
    if bits >= 32:
        return t
    L = 2 ** (bits - 1) - 1
    s = t.abs().max()
    if s == 0:
        return t.clone()
    return torch.round(t / s * L).clamp(-L, L) * (s / L)


def quantized_bytes(numel: int, bits: int) -> int:
    return numel * 4 if bits >= 32 else (numel * bits + 7) // 8 + 4


class Nesterov:
    """The outer optimizer, written out (it is PyTorch's SGD(nesterov=True) on Δ)."""

    def __init__(self, lr: float = 0.7, momentum: float = 0.9):
        self.lr, self.mu = lr, momentum
        self.m: dict[int, torch.Tensor] = {}

    def step(self, i: int, theta: torch.Tensor, delta: torch.Tensor) -> None:
        if self.mu == 0:
            theta -= self.lr * delta
            return
        m = self.m.get(i)
        m = delta.clone() if m is None else m.mul_(self.mu).add_(delta)
        self.m[i] = m
        theta -= self.lr * (delta + self.mu * m)
