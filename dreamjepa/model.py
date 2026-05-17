"""DreamJEPA orchestrator: quantize -> absorbing-state diffusion -> transformer.

Glues together FSQ quantization, absorbing-state discrete diffusion, and the
bidirectional transition transformer into a single nn.Module with a
``training_step`` and a ``rollout`` API. The model is *latent-encoder
agnostic*: it consumes continuous latent trajectories of shape ``(B, T, D)``
from any upstream encoder.

Token layout
------------
We use ``tokens_per_step = 1`` and a single joint codebook of size
``prod(levels)``. This keeps the implementation simple and is appropriate
for small-to-medium D (where ``prod(levels)`` stays under a few thousand,
e.g. ``levels=[7, 7]`` -> 49 codes). For high-dimensional latents, switch to
``tokens_per_step = D`` with per-dim sub-tokenisation -- a clean follow-up
once the dynamics signal validates on toys.

Training is masked-prediction cross-entropy. Rollout uses iterative
unmasking from an optional known prefix, with the prefix clamped through
the sampler so it survives exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from dreamjepa.diffusion import AbsorbingDiffusion
from dreamjepa.quantizer import FSQ
from dreamjepa.transition import LatentTransitionTransformer


@dataclass
class DreamJEPAConfig:
    """Hyperparameter container."""

    latent_dim: int
    traj_len: int
    fsq_levels: List[int] = field(default_factory=lambda: [7, 7])
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    ffn_dim: int = 384
    dropout: float = 0.1
    cond_dim: int = 0
    num_sampling_steps: int = 64
    loss_weighting: str = "uniform"
    t_eps: float = 1e-3

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DreamJEPAConfig":
        return cls(**d)


class DreamJEPA(nn.Module):
    """Discrete diffusion over FSQ-quantized JEPA latent trajectories."""

    def __init__(self, config: DreamJEPAConfig) -> None:
        super().__init__()
        if len(config.fsq_levels) != config.latent_dim:
            raise ValueError(
                f"fsq_levels has length {len(config.fsq_levels)} but "
                f"latent_dim={config.latent_dim}; they must match."
            )
        self.config = config

        self.quantizer = FSQ(config.fsq_levels)
        self.diffusion = AbsorbingDiffusion(
            vocab_size=self.quantizer.codebook_size,
            num_sampling_steps=config.num_sampling_steps,
            t_eps=config.t_eps,
        )
        self.transition = LatentTransitionTransformer(
            full_vocab=self.diffusion.full_vocab,
            output_vocab=self.diffusion.vocab_size,
            traj_len=config.traj_len,
            tokens_per_step=1,
            d_model=config.d_model,
            n_layers=config.n_layers,
            n_heads=config.n_heads,
            ffn_dim=config.ffn_dim,
            dropout=config.dropout,
            cond_dim=config.cond_dim,
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode_trajectory(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Continuous latents (B, T, D) -> (token indices (B, T), dequantized z_q (B, T, D))."""
        if z.dim() != 3:
            raise ValueError(f"encode_trajectory expects (B, T, D), got {tuple(z.shape)}")
        B, T, D = z.shape
        if T != self.config.traj_len:
            raise ValueError(
                f"encode_trajectory: T={T} != traj_len={self.config.traj_len}"
            )
        if D != self.config.latent_dim:
            raise ValueError(
                f"encode_trajectory: D={D} != latent_dim={self.config.latent_dim}"
            )
        z_q, idx = self.quantizer.quantize_to_indices(z)
        return idx, z_q

    def decode_tokens(self, idx: torch.Tensor) -> torch.Tensor:
        """Token indices (B, T) -> dequantized continuous latents (B, T, D)."""
        return self.quantizer.indices_to_codes(idx)

    def training_step(
        self,
        z: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Single optimization step.

        Returns
        -------
        loss : scalar tensor
        metrics : dict of float (loss, mask_frac, t_mean, top1_acc)
        """
        idx, _ = self.encode_trajectory(z)
        B = idx.shape[0]
        t = self.diffusion.sample_t(B, device=z.device)
        x_t, masked = self.diffusion.q_sample(idx, t)
        logits = self.transition(x_t, t, condition)
        loss = self.diffusion.loss(
            logits, idx, masked, t, weighting=self.config.loss_weighting
        )

        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            top1 = ((pred == idx) & masked).float().sum() / masked.float().sum().clamp(min=1)
            mask_frac = masked.float().mean()
        metrics = {
            "loss": float(loss.detach().cpu().item()),
            "mask_frac": float(mask_frac.cpu().item()),
            "t_mean": float(t.mean().cpu().item()),
            "top1_acc_masked": float(top1.cpu().item()),
        }
        return loss, metrics

    @torch.no_grad()
    def rollout(
        self,
        batch_size: int = 1,
        init_z: Optional[torch.Tensor] = None,
        condition: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Generate a full trajectory, optionally conditioned on a known prefix.

        Parameters
        ----------
        batch_size : int
            Number of independent rollouts (ignored if init_z is provided).
        init_z : (B, T_init, D) optional
            Known prefix in continuous latent space. Will be quantized and
            clamped through the sampler.
        condition : (B, cond_dim) optional
            External condition vector (e.g. molecule embedding).
        num_steps : int, optional
            Number of diffusion sampling steps.
        temperature : float
            Softmax temperature.

        Returns
        -------
        z : (B, T, D) continuous latent trajectory.
        """
        T = self.config.traj_len
        device = self.device

        if init_z is not None:
            if init_z.dim() != 3 or init_z.shape[-1] != self.config.latent_dim:
                raise ValueError(
                    f"rollout: init_z must be (B, T_init, {self.config.latent_dim}), "
                    f"got {tuple(init_z.shape)}"
                )
            B, T_init, _ = init_z.shape
            if T_init >= T:
                raise ValueError(
                    f"rollout: init_z provides {T_init} steps but traj_len={T}; "
                    "nothing to generate."
                )
            init_z_full = torch.full(
                (B, T, self.config.latent_dim), 0.0, device=device, dtype=init_z.dtype
            )
            init_z_full[:, :T_init] = init_z.to(device)
            prefix_idx, _ = self.encode_trajectory(init_z_full)
            init_tokens = torch.full(
                (B, T), self.diffusion.mask_token, dtype=torch.long, device=device
            )
            init_tokens[:, :T_init] = prefix_idx[:, :T_init]
            clamp_mask = torch.zeros(B, T, dtype=torch.bool, device=device)
            clamp_mask[:, :T_init] = True
        else:
            B = batch_size
            init_tokens = None
            clamp_mask = None

        sampled = self.diffusion.sample(
            self.transition,
            shape=(B, T),
            condition=condition,
            num_steps=num_steps,
            device=device,
            temperature=temperature,
            init_tokens=init_tokens,
            clamp_mask=clamp_mask,
        )
        return self.decode_tokens(sampled)

    def save_checkpoint(self, path: str, extra: Optional[Dict[str, Any]] = None) -> None:
        from pathlib import Path

        ckpt = {
            "model_state_dict": self.state_dict(),
            "config": self.config.to_dict(),
        }
        if extra:
            ckpt["extra"] = extra
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, path)

    @classmethod
    def load_from_checkpoint(
        cls, path: str, map_location: Optional[Any] = None
    ) -> "DreamJEPA":
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        config = DreamJEPAConfig.from_dict(ckpt["config"])
        model = cls(config)
        model.load_state_dict(ckpt["model_state_dict"])
        return model


def count_parameters(model: nn.Module, only_trainable: bool = False) -> int:
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


__all__ = ["DreamJEPA", "DreamJEPAConfig", "count_parameters"]
