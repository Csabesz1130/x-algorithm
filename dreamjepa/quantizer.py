"""Finite Scalar Quantization (Mentzer et al., 2023).

Per-dimension scalar quantization with a fixed grid and straight-through
gradients. Replaces VQ-VAE for the discrete-diffusion substrate: no codebook
learning, no collapse, deterministic indexing, trivial round-trip.

Token indices are computed via mixed-radix encoding of the per-dimension
quantized values, so the total codebook size is ``prod(levels)``.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn


def round_ste(z: torch.Tensor) -> torch.Tensor:
    """Round with straight-through gradient: gradient flows as identity."""
    return z + (z.round() - z).detach()


class FSQ(nn.Module):
    """Finite scalar quantizer.

    Parameters
    ----------
    levels : sequence of int
        Number of quantization levels per latent dimension. Each level count
        should be >= 2. ``len(levels)`` is the latent dimensionality D.

    Notes
    -----
    For each dimension ``d`` with level count ``L_d``, the input is bounded via
    ``tanh`` then scaled to the symmetric integer grid ``{-(L_d-1)/2, ...,
    (L_d-1)/2}``. The token index is the mixed-radix encoding of the per-dim
    integer codes.
    """

    def __init__(self, levels: Sequence[int]) -> None:
        super().__init__()
        levels = tuple(int(L) for L in levels)
        if any(L < 2 for L in levels):
            raise ValueError(f"FSQ levels must all be >= 2, got {levels}")
        self.levels: Tuple[int, ...] = levels
        self.num_dims: int = len(levels)

        codebook_size = 1
        for L in levels:
            codebook_size *= L
        self.codebook_size: int = codebook_size

        # Mixed-radix basis: idx = sum_d code_d * basis_d, where
        # basis_d = prod_{d' > d} L_{d'}. So basis[-1] = 1.
        basis = []
        acc = 1
        for L in reversed(levels):
            basis.append(acc)
            acc *= L
        basis.reverse()

        self.register_buffer("_levels_t", torch.tensor(levels, dtype=torch.float32))
        self.register_buffer("_basis", torch.tensor(basis, dtype=torch.long))

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        """Map z to the open interval (-(L-1)/2, (L-1)/2) per dim, via tanh."""
        if z.shape[-1] != self.num_dims:
            raise ValueError(
                f"FSQ.bound: expected last dim {self.num_dims}, got {z.shape[-1]}"
            )
        half = (self._levels_t - 1.0) * 0.5
        return torch.tanh(z) * half

    def quantize(self, z: torch.Tensor) -> torch.Tensor:
        """Bound + round with straight-through. Returns dequantized values."""
        return round_ste(self.bound(z))

    def codes_to_indices(self, z_q: torch.Tensor) -> torch.Tensor:
        """Map dequantized values (last dim = D) to integer token indices."""
        if z_q.shape[-1] != self.num_dims:
            raise ValueError(
                f"FSQ.codes_to_indices: expected last dim {self.num_dims}, "
                f"got {z_q.shape[-1]}"
            )
        half = (self._levels_t - 1.0) * 0.5
        levels_long = self._levels_t.long()
        codes = (z_q + half).round().long()
        codes = codes.clamp(min=torch.zeros_like(levels_long), max=levels_long - 1)
        return (codes * self._basis).sum(dim=-1)

    def indices_to_codes(self, idx: torch.Tensor) -> torch.Tensor:
        """Inverse: integer token indices -> dequantized values (..., D)."""
        if idx.dtype != torch.long:
            idx = idx.long()
        half = (self._levels_t - 1.0) * 0.5
        out = []
        rem = idx
        for d in range(self.num_dims):
            L = int(self.levels[d])
            b = int(self._basis[d].item())
            code_d = (rem // b) % L
            out.append(code_d.float() - float(half[d].item()))
        return torch.stack(out, dim=-1)

    def quantize_to_indices(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """One-shot: continuous z -> (dequantized z_q, token indices)."""
        z_q = self.quantize(z)
        idx = self.codes_to_indices(z_q.detach())
        return z_q, idx


__all__ = ["FSQ", "round_ste"]
