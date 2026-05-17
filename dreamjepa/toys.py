"""Synthetic latent trajectory generators for architecture validation.

These toys play the role of "Brownian-on-latent" stand-ins for real MD
trajectories. They produce (B, T, D) continuous tensors that DreamJEPA can
consume directly. The accompanying diagnostic metrics (autocorrelation,
basin-occupancy) let us check whether learned rollouts recover the true
dynamics rather than just the stationary distribution.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch


# -----------------------------------------------------------------------------
# Generators
# -----------------------------------------------------------------------------


def generate_ou_trajectory(
    batch_size: int,
    traj_len: int,
    latent_dim: int = 2,
    theta: float = 0.4,
    sigma: float = 0.6,
    dt: float = 1.0,
    mu: Optional[torch.Tensor] = None,
    init_z: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Ornstein-Uhlenbeck process in R^D.

    ``dz = -theta * (z - mu) * dt + sigma * sqrt(dt) * dW``

    Returns ``(batch_size, traj_len, latent_dim)``.
    """
    if mu is None:
        mu = torch.zeros(latent_dim)
    if mu.shape != (latent_dim,):
        raise ValueError(f"mu must have shape ({latent_dim},), got {tuple(mu.shape)}")

    z = torch.zeros(batch_size, traj_len, latent_dim)
    if init_z is None:
        if generator is not None:
            init_z = torch.randn(batch_size, latent_dim, generator=generator) * 0.5
        else:
            init_z = torch.randn(batch_size, latent_dim) * 0.5
    z[:, 0] = init_z

    sqrt_dt = dt ** 0.5
    for t in range(1, traj_len):
        if generator is not None:
            eps = torch.randn(batch_size, latent_dim, generator=generator)
        else:
            eps = torch.randn(batch_size, latent_dim)
        drift = -theta * (z[:, t - 1] - mu) * dt
        z[:, t] = z[:, t - 1] + drift + sigma * sqrt_dt * eps
    return z


def generate_double_well_trajectory(
    batch_size: int,
    traj_len: int,
    sigma: float = 0.35,
    dt: float = 0.05,
    init_basin_prob: float = 0.5,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Overdamped Langevin in a 2D double-well potential.

    Potential ``U(x, y) = (x^2 - 1)^2 / 4 + 0.5 * y^2`` -- two basins at
    ``(-1, 0)`` and ``(+1, 0)``. Trajectories occasionally hop basins,
    giving DreamJEPA something with non-trivial multimodal dynamics to
    capture.

    Returns ``(batch_size, traj_len, 2)``.
    """
    z = torch.zeros(batch_size, traj_len, 2)
    if generator is not None:
        basin_choice = torch.rand(batch_size, generator=generator) < init_basin_prob
    else:
        basin_choice = torch.rand(batch_size) < init_basin_prob
    z[:, 0, 0] = torch.where(basin_choice, torch.full_like(basin_choice, -1.0, dtype=torch.float32), torch.full_like(basin_choice, 1.0, dtype=torch.float32))
    z[:, 0, 1] = 0.0

    sqrt_dt = dt ** 0.5
    for t in range(1, traj_len):
        x_prev = z[:, t - 1, 0]
        y_prev = z[:, t - 1, 1]
        # -grad U: x dim has force = -x(x^2 - 1), y dim has force = -y
        fx = -x_prev * (x_prev * x_prev - 1.0)
        fy = -y_prev
        if generator is not None:
            eps = torch.randn(batch_size, 2, generator=generator)
        else:
            eps = torch.randn(batch_size, 2)
        z[:, t, 0] = x_prev + fx * dt + sigma * sqrt_dt * eps[:, 0]
        z[:, t, 1] = y_prev + fy * dt + sigma * sqrt_dt * eps[:, 1]
    return z


# -----------------------------------------------------------------------------
# Diagnostic metrics
# -----------------------------------------------------------------------------


def estimate_autocorrelation(z: torch.Tensor, max_lag: int = 20) -> torch.Tensor:
    """Per-dim autocorrelation up to ``max_lag``.

    Parameters
    ----------
    z : (B, T, D)
    max_lag : int

    Returns
    -------
    autocorr : (max_lag, D), with autocorr[0] = 1.
    """
    if z.dim() != 3:
        raise ValueError(f"estimate_autocorrelation expects (B, T, D), got {tuple(z.shape)}")
    _, T, D = z.shape
    if max_lag >= T:
        raise ValueError(f"max_lag ({max_lag}) must be < T ({T})")
    mean = z.mean(dim=(0, 1), keepdim=True)
    centered = z - mean
    var = (centered ** 2).mean(dim=(0, 1)).clamp(min=1e-8)

    acs = []
    for lag in range(max_lag):
        if lag == 0:
            ac = torch.ones(D)
        else:
            cov = (centered[:, :-lag] * centered[:, lag:]).mean(dim=(0, 1))
            ac = cov / var
        acs.append(ac)
    return torch.stack(acs)


def basin_occupancy(z: torch.Tensor, axis: int = 0, threshold: float = 0.0) -> Tuple[float, float]:
    """Fraction of frames with ``z[..., axis] < threshold`` vs ``>= threshold``.

    For the double-well toy with basins at x=-1 and x=+1, this estimates the
    relative population of the two basins. Equilibrium is 50/50 by symmetry.
    """
    flat = z[..., axis].reshape(-1)
    left = float((flat < threshold).float().mean().item())
    return left, 1.0 - left


def basin_switching_rate(z: torch.Tensor, axis: int = 0, threshold: float = 0.0) -> float:
    """Per-step probability of crossing ``threshold`` along ``axis``.

    Averages across batch and time. A useful coarse stat: if the model only
    learned the stationary distribution but not the dynamics, this will be
    far too high (uncorrelated crossings).
    """
    if z.dim() != 3:
        raise ValueError(f"basin_switching_rate expects (B, T, D), got {tuple(z.shape)}")
    side = (z[..., axis] >= threshold).long()
    flips = (side[:, 1:] != side[:, :-1]).float().mean()
    return float(flips.item())


__all__ = [
    "generate_ou_trajectory",
    "generate_double_well_trajectory",
    "estimate_autocorrelation",
    "basin_occupancy",
    "basin_switching_rate",
]
