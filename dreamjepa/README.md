# DreamJEPA — discrete diffusion in JEPA latent space

DreamJEPA is the algorithmic core for modelling **dynamics** over learned
representations. Where AlphaFold / Boltz-2 give static structures, DreamJEPA
models how a system *evolves over time* in a learned latent space: how a
PROTAC unbinds, how a molecular glue forms a ternary complex, how a protein
conformational ensemble interconverts. The substrate is **absorbing-state
discrete diffusion** over **FSQ-quantized** JEPA latents, with a bidirectional
transformer as the transition model.

This package is intentionally **encoder-agnostic** — it operates on generic
continuous latent trajectories of shape `(B, T, D)` and knows nothing about
molecules. The bridge to MolecularJEPA / Boltz-2 lives in
`targetgraph_research_suite` as a thin adapter.

## What's in the box

| File | Role |
| --- | --- |
| `quantizer.py` | `FSQ` — per-dim scalar quantization with mixed-radix indexing. No codebook learning, no collapse. |
| `diffusion.py` | `AbsorbingDiffusion` — D3PM-absorbing / MaskGIT forward corruption + loss + iterative-unmasking sampler with clamped-prefix support. |
| `transition.py` | `LatentTransitionTransformer` — bidirectional transformer with time-position embeddings, FiLM diffusion-time modulation, and optional external condition vector. |
| `model.py` | `DreamJEPA` — orchestrator. `training_step(z)` and `rollout(init_z=...)`. |
| `toys.py` | Synthetic OU and double-well trajectory generators + diagnostic metrics (autocorrelation, basin occupancy, basin switching rate). |
| `__main__.py` | Smoke test: trains on 2D OU for 2000 steps, samples, compares stats, round-trips checkpoint. |

Run the smoke test:

```bash
python -m dreamjepa
```

## What this slice validates

- Full forward+backward+sampling pipeline runs without runtime errors.
- Training loss drops well below the uniform-prior NLL floor (`log(codebook_size)`).
- Top-1 masked-token accuracy beats random by a wide margin.
- Iterative-unmasking sampler produces valid token sequences and clamped
  prefixes survive sampling exactly (verified to bit-precision).
- Checkpoint round-trips produce identical token indices on identical input.
- Diagnostic metrics (autocorrelation, basin occupancy, basin switching)
  are available to compare learned vs ground-truth dynamics.

## What this slice does NOT yet do

This is the **architecture validation** slice. The training quality on the
synthetic toy is intentionally modest:

- The smoke-test rollout autocorrelation overshoots ground truth (rollouts
  are too smooth) and the basin split is asymmetric.
- These reflect 2000-step CPU training on a fresh random init, not a
  fundamental architecture limit.

Next slices (each one its own PR):

1. **Training recipe.** Cosine LR schedule + warmup, longer runs on GPU, t
   importance sampling, EMA weights. Convergence target: autocorrelation L1
   diff < 0.05 on the OU toy, < 0.10 on the double-well toy.
2. **Public MD ingestion.** Loaders for ATLAS / mdCATH / MISATO that produce
   `(B, T, D_latent)` trajectories via a frozen JEPA encoder. Lives in
   `targetgraph_research_suite`.
3. **MolecularJEPA bridge.** Adapter that runs `MolecularJEPA.encode_smiles`
   per frame and feeds DreamJEPA. Lives in `targetgraph_research_suite`.
4. **Boltz-2 trajectory wrapper.** Ensemble sampling + short relaxation to
   produce pseudo-trajectories for chemistries lacking public MD. Lives in
   `boltz`.
5. **Per-dimension tokenisation.** For high-D latents where `prod(levels)`
   blows up. Each timestep becomes `D` tokens with shared per-dim heads.
6. **Conditional model.** Wire `cond_dim > 0` through to real molecule /
   pocket embeddings.

## Design notes

**Why discrete diffusion?** Continuous Gaussian diffusion in JEPA latent
space is the obvious alternative. Discrete diffusion buys us: (a) a clean
log-likelihood objective with no variance-of-noise headaches; (b) iterative
refinement at sampling time with explicit confidence-based scheduling, which
is empirically robust on multi-modal distributions like conformational
basins; (c) trivial conditional sampling via token clamping; (d) shared
machinery with the rest of the JEPA stack which already uses categorical
heads.

**Why FSQ over VQ-VAE?** FSQ has no codebook collapse, no commitment loss,
no straight-through entropy issues. The grid is fixed, the index is
deterministic, and round-tripping is exact up to the rounding budget. For
small-to-medium D, the joint codebook of `prod(levels)` is tractable; for
high D, we'll move to per-dim tokenisation (planned).

**Why absorbing-state diffusion over uniform-state?** Absorbing-state
(MASK / D3PM-absorbing) is strictly more sample-efficient at training and
gives a clean MaskGIT sampler. Uniform-state injects more noise but doesn't
help on small finite vocabularies.

**Why FiLM for diffusion-time conditioning?** Same recipe as DiT — zero-
initialized FiLM gates ensure the model starts as token-id-only-aware and
gradually learns to use t. The standard ablation for diffusion transformers
on small data.
