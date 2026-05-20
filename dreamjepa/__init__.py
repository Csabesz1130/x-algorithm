"""DreamJEPA: discrete diffusion in JEPA latent space for trajectory modelling.

This is the model-agnostic core. It operates on continuous latent trajectories
``(B, T, D_latent)`` produced by any upstream encoder (MolecularJEPA, V-JEPA,
etc.) and learns a generative model of trajectory dynamics via absorbing-state
discrete diffusion over FSQ-quantized latents.

Public API
----------
DreamJEPA
    End-to-end module: quantize -> diffuse -> transformer transition.
DreamJEPAConfig
    Hyperparameter container, round-trippable via ``to_dict``/``from_dict``.
FSQ
    Finite scalar quantizer with mixed-radix token indexing.
AbsorbingDiffusion
    Discrete-time absorbing-state diffusion process (D3PM / MaskGIT family).
LatentTransitionTransformer
    Bidirectional transformer over (time x dim) tokens with diffusion-time
    and external condition embeddings.
toys
    Synthetic trajectory generators (OU, double-well) and diagnostic metrics.

The DreamJEPA core does NOT depend on any molecular code; it can be trained on
arbitrary continuous latent trajectories. The intended bridge to MolecularJEPA
is a thin adapter living in the ``targetgraph_research_suite`` repo that
encodes molecules through MolecularJEPA, feeds the per-frame latents to
DreamJEPA as ``(B, T, D_latent)``, and consumes rollouts back through the
MolecularJEPA decoder / nearest-neighbour search.
"""

from dreamjepa.quantizer import FSQ, round_ste
from dreamjepa.diffusion import AbsorbingDiffusion
from dreamjepa.transition import LatentTransitionTransformer
from dreamjepa.model import DreamJEPA, DreamJEPAConfig
from dreamjepa import toys

__all__ = [
    "FSQ",
    "round_ste",
    "AbsorbingDiffusion",
    "LatentTransitionTransformer",
    "DreamJEPA",
    "DreamJEPAConfig",
    "toys",
]
