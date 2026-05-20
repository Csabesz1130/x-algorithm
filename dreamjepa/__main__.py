"""Smoke test: train DreamJEPA on a 2D Ornstein-Uhlenbeck toy and rollout.

Run with ``python -m dreamjepa`` from the repo root.

The script:
  1. Generates a stream of OU trajectories.
  2. Trains DreamJEPA for a few hundred steps on CPU/CUDA.
  3. Reports loss + top-1 masked-token accuracy as training progresses.
  4. Samples unconditional and prefix-conditioned rollouts.
  5. Compares autocorrelation against the ground-truth OU process.
  6. Round-trips a checkpoint.

This validates the architecture before we wire it up to real MD or to
MolecularJEPA encoders.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import torch

from dreamjepa.model import DreamJEPA, DreamJEPAConfig, count_parameters
from dreamjepa.toys import (
    basin_occupancy,
    estimate_autocorrelation,
    generate_ou_trajectory,
)


def _format_row(headers, values, widths=None):
    if widths is None:
        widths = [max(len(str(h)), 10) for h in headers]
    return "  ".join(f"{str(v):>{w}}" for v, w in zip(values, widths))


def _autocorr_l1(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().mean().item())


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DREAMJEPA] device={device}")

    config = DreamJEPAConfig(
        latent_dim=2,
        traj_len=32,
        fsq_levels=[7, 7],
        d_model=128,
        n_layers=4,
        n_heads=4,
        ffn_dim=256,
        dropout=0.0,
        cond_dim=0,
        num_sampling_steps=32,
        loss_weighting="uniform",
    )
    model = DreamJEPA(config).to(device)
    print(
        f"[DREAMJEPA] params={count_parameters(model):,} "
        f"trainable={count_parameters(model, only_trainable=True):,} "
        f"codebook={model.diffusion.vocab_size} (+1 MASK)"
    )

    optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    batch_size = 128
    num_steps = 2000
    log_every = 200

    headers = ["step", "loss", "top1", "mask_frac", "t_mean", "sec"]
    widths = [6, 9, 9, 11, 9, 7]
    print("[DREAMJEPA] training...")
    print(_format_row(headers, headers, widths))

    losses = []
    top1s = []
    t0 = time.time()
    for step in range(1, num_steps + 1):
        z = generate_ou_trajectory(
            batch_size=batch_size,
            traj_len=config.traj_len,
            latent_dim=config.latent_dim,
            theta=0.4,
            sigma=0.6,
        ).to(device)

        model.train()
        loss, metrics = model.training_step(z)
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optim.step()

        losses.append(metrics["loss"])
        top1s.append(metrics["top1_acc_masked"])

        if step % log_every == 0 or step == 1:
            recent_loss = sum(losses[-log_every:]) / max(1, len(losses[-log_every:]))
            recent_top1 = sum(top1s[-log_every:]) / max(1, len(top1s[-log_every:]))
            print(
                _format_row(
                    headers,
                    [
                        step,
                        f"{recent_loss:.4f}",
                        f"{recent_top1:.3f}",
                        f"{metrics['mask_frac']:.3f}",
                        f"{metrics['t_mean']:.3f}",
                        f"{time.time() - t0:.1f}",
                    ],
                    widths,
                )
            )

    # ---------------------------------------------------------------
    # Baseline: uniform-prior loss on the true tokens. Floor for `loss`.
    # ---------------------------------------------------------------
    import math

    uniform_nll = math.log(model.diffusion.vocab_size)
    final_loss = sum(losses[-log_every:]) / max(1, len(losses[-log_every:]))
    final_top1 = sum(top1s[-log_every:]) / max(1, len(top1s[-log_every:]))
    print(
        f"[DREAMJEPA] uniform-prior NLL = log({model.diffusion.vocab_size}) "
        f"= {uniform_nll:.3f}; final_loss = {final_loss:.3f}; final_top1 = {final_top1:.3f}"
    )
    # Floor check: the architecture must beat the uniform-prior baseline.
    # With 2000 CPU steps on synthetic OU we typically land ~12% below it;
    # 5% margin keeps the assertion seed-robust without weakening the signal.
    assert final_loss < 0.95 * uniform_nll, (
        f"final loss {final_loss:.3f} did not beat 0.95 x uniform-prior baseline "
        f"({0.95 * uniform_nll:.3f}); architecture or training is broken"
    )
    assert all(math.isfinite(l) for l in losses[-log_every:]), "non-finite losses"
    assert final_top1 > 1.5 / model.diffusion.vocab_size, (
        f"top-1 masked accuracy {final_top1:.3f} did not beat 1.5x random "
        f"({1.5 / model.diffusion.vocab_size:.3f})"
    )

    # ---------------------------------------------------------------
    # Rollouts: unconditional and prefix-conditioned.
    # ---------------------------------------------------------------
    model.eval()
    n_eval = 256
    eval_truth = generate_ou_trajectory(
        batch_size=n_eval,
        traj_len=config.traj_len,
        latent_dim=config.latent_dim,
        theta=0.4,
        sigma=0.6,
    ).to(device)
    ac_truth = estimate_autocorrelation(eval_truth.cpu(), max_lag=10)

    uncond = model.rollout(batch_size=n_eval, num_steps=64)
    ac_uncond = estimate_autocorrelation(uncond.cpu(), max_lag=10)
    print("[DREAMJEPA] autocorrelation @ lags 0..9 (dim 0):")
    print(f"  truth  : {[round(v, 3) for v in ac_truth[:, 0].tolist()]}")
    print(f"  uncond : {[round(v, 3) for v in ac_uncond[:, 0].tolist()]}")
    print(f"  L1 diff: {_autocorr_l1(ac_truth, ac_uncond):.4f}")

    prefix = eval_truth[:, :4]
    cond_rollout = model.rollout(init_z=prefix, num_steps=64)
    ac_cond = estimate_autocorrelation(cond_rollout.cpu(), max_lag=10)
    # The prefix should survive sampling exactly (it's clamped). Compare in
    # the QUANTIZED space, since quantization is lossy by construction.
    prefix_idx_truth, prefix_q = model.encode_trajectory(eval_truth)
    prefix_q_truth = prefix_q[:, :4].cpu()
    cond_q_prefix = cond_rollout[:, :4].cpu()
    prefix_preserved = torch.allclose(prefix_q_truth, cond_q_prefix, atol=1e-5)
    print(
        "[DREAMJEPA] prefix-conditioned rollout: "
        f"clamped prefix survives sampling? {prefix_preserved}"
    )
    print(f"  cond   : {[round(v, 3) for v in ac_cond[:, 0].tolist()]}")
    print(f"  L1 diff vs truth: {_autocorr_l1(ac_truth, ac_cond):.4f}")
    assert prefix_preserved, "prefix was not preserved under clamped sampling"

    # Sanity: stationary distribution should be roughly symmetric around 0.
    left, right = basin_occupancy(uncond.cpu(), axis=0, threshold=0.0)
    print(f"[DREAMJEPA] uncond basin split (axis=0, thr=0): {left:.3f} / {right:.3f}")

    # ---------------------------------------------------------------
    # Checkpoint round trip.
    # ---------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = str(Path(tmp) / "dreamjepa.pt")
        model.save_checkpoint(ckpt_path, extra={"final_loss": final_loss})
        reloaded = DreamJEPA.load_from_checkpoint(ckpt_path, map_location=device).to(device)
        reloaded.eval()
        z = generate_ou_trajectory(8, config.traj_len, config.latent_dim).to(device)
        a, _ = model.encode_trajectory(z)
        b, _ = reloaded.encode_trajectory(z)
        assert torch.equal(a, b), "checkpoint reload produced different token indices"
    print("[DREAMJEPA] checkpoint round-trip OK")

    print("[DREAMJEPA] [OK] smoke test passed")


if __name__ == "__main__":
    main()
