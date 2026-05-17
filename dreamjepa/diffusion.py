"""Absorbing-state discrete diffusion (D3PM-absorbing / MaskGIT family).

Each token is independently corrupted to a special MASK state with probability
``t`` at diffusion time ``t in [0, 1]``. The model parameterises ``p_theta(x_0
| x_t)`` and is trained with cross-entropy on the masked positions. Sampling
is iterative unmasking: start from all-MASK, predict logits, reveal the
highest-confidence positions, repeat.

This formulation gives discrete diffusion a clean, log-likelihood-aligned
training signal that scales independently with sequence length, and supports
conditional generation by clamping known tokens through the sampler.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# Type alias for the transition model used during sampling.
# Signature: (x_t: (B, L) long, t: (B,) float, condition: Optional[Tensor]) -> logits (B, L, V)
TransitionFn = Callable[[torch.Tensor, torch.Tensor, Optional[torch.Tensor]], torch.Tensor]


class AbsorbingDiffusion(nn.Module):
    """Absorbing-state discrete diffusion process.

    Parameters
    ----------
    vocab_size : int
        Number of *real* token classes (the model's output head has this many
        logits). The MASK token is appended as id ``vocab_size`` so the input
        embedding table needs ``vocab_size + 1`` rows.
    num_sampling_steps : int
        Default number of iterative-unmasking steps used by :meth:`sample`.
    t_eps : float
        Lower bound on diffusion time during training. Keeps the 1/t weighting
        finite if used and avoids the degenerate t=0 case where nothing is
        masked.
    """

    def __init__(
        self,
        vocab_size: int,
        num_sampling_steps: int = 64,
        t_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
        self.vocab_size: int = int(vocab_size)
        self.mask_token: int = int(vocab_size)
        self.full_vocab: int = int(vocab_size) + 1
        self.num_sampling_steps: int = int(num_sampling_steps)
        self.t_eps: float = float(t_eps)

    def sample_t(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Uniform diffusion times in ``[t_eps, 1)`` of shape ``(B,)``."""
        return torch.rand(batch_size, device=device) * (1.0 - self.t_eps) + self.t_eps

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        keep_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward corruption: each position independently masked with prob ``t``.

        Parameters
        ----------
        x0 : (B, L) long
            Clean tokens.
        t : (B,) float in [0, 1]
            Per-sample masking probability.
        keep_mask : (B, L) bool, optional
            If provided, positions where ``keep_mask`` is True are never masked
            (used for conditional generation with clamped context tokens).

        Returns
        -------
        x_t : (B, L) long
            Corrupted sequence (MASK at corrupted positions).
        masked : (B, L) bool
            True at positions that were corrupted.
        """
        if x0.dim() != 2:
            raise ValueError(f"q_sample expects x0 of shape (B, L), got {tuple(x0.shape)}")
        B, L = x0.shape
        if t.shape != (B,):
            raise ValueError(f"q_sample: t must have shape ({B},), got {tuple(t.shape)}")
        u = torch.rand(B, L, device=x0.device)
        masked = u < t.unsqueeze(-1)
        if keep_mask is not None:
            masked = masked & ~keep_mask
        x_t = torch.where(masked, torch.full_like(x0, self.mask_token), x0)
        return x_t, masked

    def loss(
        self,
        logits: torch.Tensor,
        x0: torch.Tensor,
        masked: torch.Tensor,
        t: torch.Tensor,
        weighting: str = "uniform",
    ) -> torch.Tensor:
        """Cross-entropy on masked positions.

        Parameters
        ----------
        logits : (B, L, vocab_size)
            Model logits over real tokens (no MASK class in the output).
        x0 : (B, L) long
            Clean targets.
        masked : (B, L) bool
            Positions that were corrupted in the forward process.
        t : (B,) float
            Diffusion times (used for weighting variants).
        weighting : {"uniform", "elbo"}
            "uniform": plain mean CE over masked positions.
            "elbo": each sample's CE divided by ``t``, then averaged (continuous-
            time D3PM-absorbing weighting, up to a constant).
        """
        B, L, V = logits.shape
        if V != self.vocab_size:
            raise ValueError(
                f"loss: logits last dim must be vocab_size={self.vocab_size}, got {V}"
            )
        flat_logits = logits.reshape(-1, V)
        flat_targets = x0.reshape(-1)
        flat_masked = masked.reshape(-1)
        if not flat_masked.any():
            return logits.new_zeros(())

        if weighting == "uniform":
            sel_logits = flat_logits[flat_masked]
            sel_targets = flat_targets[flat_masked]
            return F.cross_entropy(sel_logits, sel_targets)

        if weighting == "elbo":
            ce_all = F.cross_entropy(flat_logits, flat_targets, reduction="none").view(B, L)
            ce_all = ce_all * masked.float()
            per_sample = ce_all.sum(dim=-1) / masked.float().sum(dim=-1).clamp(min=1.0)
            return (per_sample / t.clamp(min=self.t_eps)).mean()

        raise ValueError(f"unknown weighting: {weighting!r}")

    @torch.no_grad()
    def sample(
        self,
        model: TransitionFn,
        shape: Tuple[int, int],
        condition: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        device: Optional[torch.device] = None,
        temperature: float = 1.0,
        init_tokens: Optional[torch.Tensor] = None,
        clamp_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Iterative-unmasking sampler (MaskGIT-style).

        At each step, predict logits for currently-masked positions, sample
        from the per-position categorical, and reveal the
        ``ceil(num_masked / steps_remaining)`` positions with the highest
        confidence per sample.

        Parameters
        ----------
        model : callable
            Function (x_t, t, condition) -> logits (B, L, vocab_size).
        shape : (B, L)
            Output shape.
        condition : optional tensor
            Passed through to ``model``.
        num_steps : int, optional
            Number of unmasking steps. Defaults to ``self.num_sampling_steps``.
        temperature : float
            Softmax temperature applied during sampling (1.0 = unbiased).
        init_tokens : (B, L) long, optional
            Initial token state. Positions equal to ``mask_token`` will be
            generated; other positions are taken as known context.
        clamp_mask : (B, L) bool, optional
            Positions where True are *never* re-masked or resampled. Useful
            for conditional rollout when ``init_tokens`` contains a known
            prefix that must survive sampling exactly.
        """
        steps = int(num_steps or self.num_sampling_steps)
        if steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {steps}")
        B, L = shape

        if init_tokens is None:
            if device is None:
                raise ValueError("sample: provide either init_tokens or device")
            x = torch.full((B, L), self.mask_token, dtype=torch.long, device=device)
        else:
            if init_tokens.shape != (B, L):
                raise ValueError(
                    f"sample: init_tokens shape {tuple(init_tokens.shape)} != {(B, L)}"
                )
            x = init_tokens.clone()
            device = x.device

        for step in range(steps):
            mask_now = x == self.mask_token
            if clamp_mask is not None:
                mask_now = mask_now & ~clamp_mask
            if not mask_now.any():
                break
            t_val = 1.0 - step / steps
            t = torch.full((B,), t_val, device=device)
            logits = model(x, t, condition)
            if logits.shape != (B, L, self.vocab_size):
                raise ValueError(
                    f"sample: model returned logits {tuple(logits.shape)}, "
                    f"expected {(B, L, self.vocab_size)}"
                )
            if temperature != 1.0:
                logits = logits / max(temperature, 1e-6)
            probs = F.softmax(logits, dim=-1)
            flat_probs = probs.view(-1, self.vocab_size).clamp(min=1e-12)
            sampled = torch.multinomial(flat_probs, num_samples=1).view(B, L)
            conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)

            remaining = max(steps - step, 1)
            for b in range(B):
                num_mask_b = int(mask_now[b].sum().item())
                if num_mask_b == 0:
                    continue
                k = max(1, -(-num_mask_b // remaining))  # ceil(num_mask / remaining)
                conf_b = conf[b].masked_fill(~mask_now[b], float("-inf"))
                topk = conf_b.topk(k).indices
                x[b, topk] = sampled[b, topk]

        return x


__all__ = ["AbsorbingDiffusion", "TransitionFn"]
