"""Bidirectional transformer that predicts clean tokens from a noisy sequence.

Inputs are a flat token sequence (length L = T * D_tokens_per_step), a per-
sample diffusion-time scalar, and an optional external condition vector. The
model embeds tokens, adds learned time-position embeddings, injects the
diffusion-time embedding via FiLM-style scale+shift on each block, optionally
adds a condition embedding, and runs through N transformer blocks.

Outputs are logits over the *real* token vocabulary only (no MASK class).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


def _sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for continuous diffusion time t in [0, 1]."""
    if dim % 2 != 0:
        raise ValueError(f"sinusoidal embedding dim must be even, got {dim}")
    device = t.device
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / half
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 2.0 * math.pi
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMBlock(nn.Module):
    """Pre-norm transformer block with FiLM modulation from a time/condition vec."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        # FiLM produces (scale1, shift1, gate1, scale2, shift2, gate2)
        self.film = nn.Linear(d_model, 6 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        # t_emb: (B, d_model). FiLM params: (B, 6 * d_model) -> 6 x (B, 1, d_model)
        film = self.film(t_emb).unsqueeze(1)
        s1, b1, g1, s2, b2, g2 = film.chunk(6, dim=-1)
        h = self.ln1(x) * (1.0 + s1) + b1
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + g1 * attn_out
        h = self.ln2(x) * (1.0 + s2) + b2
        x = x + g2 * self.ffn(h)
        return x


class LatentTransitionTransformer(nn.Module):
    """Predicts clean trajectory tokens given a partially-masked sequence.

    Parameters
    ----------
    full_vocab : int
        Embedding-side vocabulary (real tokens + MASK).
    output_vocab : int
        Number of real-token classes the output head produces.
    traj_len : int
        Number of timesteps in a trajectory.
    tokens_per_step : int
        How many tokens encode one timestep (e.g. FSQ with D dims = D tokens).
    d_model : int
        Hidden dimensionality.
    n_layers : int
    n_heads : int
    ffn_dim : int
    dropout : float
    cond_dim : int, optional
        Dimensionality of an external condition vector (e.g. molecule
        embedding from MolecularJEPA). 0 disables conditioning.
    """

    def __init__(
        self,
        full_vocab: int,
        output_vocab: int,
        traj_len: int,
        tokens_per_step: int = 1,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        ffn_dim: int = 384,
        dropout: float = 0.1,
        cond_dim: int = 0,
    ) -> None:
        super().__init__()
        self.full_vocab = int(full_vocab)
        self.output_vocab = int(output_vocab)
        self.traj_len = int(traj_len)
        self.tokens_per_step = int(tokens_per_step)
        self.seq_len = self.traj_len * self.tokens_per_step
        self.d_model = int(d_model)
        self.cond_dim = int(cond_dim)

        self.token_emb = nn.Embedding(self.full_vocab, d_model)
        self.time_pos_emb = nn.Embedding(self.traj_len, d_model)
        self.dim_pos_emb = (
            nn.Embedding(self.tokens_per_step, d_model)
            if self.tokens_per_step > 1
            else None
        )
        self.emb_dropout = nn.Dropout(dropout)
        self.emb_ln = nn.LayerNorm(d_model)

        # Diffusion-time MLP: sinusoidal -> d_model
        self.t_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        if self.cond_dim > 0:
            self.cond_proj = nn.Linear(self.cond_dim, d_model)
        else:
            self.cond_proj = None

        self.blocks = nn.ModuleList([
            FiLMBlock(d_model, n_heads=n_heads, ffn_dim=ffn_dim, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, self.output_vocab)

        nn.init.normal_(self.token_emb.weight, std=0.02)
        nn.init.normal_(self.time_pos_emb.weight, std=0.02)
        if self.dim_pos_emb is not None:
            nn.init.normal_(self.dim_pos_emb.weight, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict clean-token logits.

        Parameters
        ----------
        x : (B, L) long
            Token sequence with possible MASK ids, L = traj_len * tokens_per_step.
        t : (B,) float in [0, 1]
            Diffusion times.
        condition : (B, cond_dim), optional
            External condition vector.
        """
        if x.dim() != 2:
            raise ValueError(f"forward: x must be (B, L), got {tuple(x.shape)}")
        B, L = x.shape
        if L != self.seq_len:
            raise ValueError(
                f"forward: x length {L} != seq_len {self.seq_len} "
                f"(traj_len={self.traj_len} * tokens_per_step={self.tokens_per_step})"
            )

        device = x.device
        time_idx = (
            torch.arange(self.traj_len, device=device)
            .repeat_interleave(self.tokens_per_step)
            .unsqueeze(0)
            .expand(B, L)
        )
        h = self.token_emb(x) + self.time_pos_emb(time_idx)
        if self.dim_pos_emb is not None:
            dim_idx = (
                torch.arange(self.tokens_per_step, device=device)
                .repeat(self.traj_len)
                .unsqueeze(0)
                .expand(B, L)
            )
            h = h + self.dim_pos_emb(dim_idx)
        h = self.emb_ln(self.emb_dropout(h))

        t_emb = self.t_mlp(_sinusoidal_time_embedding(t, self.d_model))
        if condition is not None:
            if self.cond_proj is None:
                raise ValueError(
                    "forward: condition supplied but cond_dim=0 at construction"
                )
            if condition.shape != (B, self.cond_dim):
                raise ValueError(
                    f"forward: condition shape {tuple(condition.shape)} != "
                    f"({B}, {self.cond_dim})"
                )
            t_emb = t_emb + self.cond_proj(condition)

        for block in self.blocks:
            h = block(h, t_emb)
        h = self.final_ln(h)
        return self.head(h)


__all__ = ["LatentTransitionTransformer"]
