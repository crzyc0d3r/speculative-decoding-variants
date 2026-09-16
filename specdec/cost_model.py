"""Relative latency accounting.

The number that decides whether speculative decoding is worth deploying is
*accepted tokens per target-model pass, after paying for drafting and for the
extra verification work*. A variant that accepts more tokens but spends longer
drafting can easily come out behind.

Everything here is denominated in one unit: **one full forward pass of the
target model = 1.0**. That keeps the comparison hardware-independent. Absolute
milliseconds depend on the GPU; the ratios do not, and the ratios are what
picks a variant.

The defaults below are order-of-magnitude figures chosen to match the regimes
described in the literature, not measurements:

* A 125M drafter against a 6.7B target is roughly 2% of a target pass per
  token, and it must run **sequentially** -- ``k`` draft tokens cost ``k``
  drafter passes. That sequential term is what caps the two-model approach.
* A trained draft *head* (EAGLE) is cheaper still, around 1%, but is likewise
  sequential because each drafted token conditions on the previous one.
* Medusa's heads run in parallel off one hidden state, so drafting cost is
  paid **once** regardless of ``k``. The bill arrives instead as extra
  verification nodes.
* Early exit reuses the target's own stack, so a draft token costs the
  ``exit_fraction`` of a full pass -- far more than a tiny head. This is why
  self-speculation reports more modest speedups while needing nothing extra.
* A diffusion drafting head refines a whole block in a fixed number of passes,
  so its cost is independent of ``k`` entirely.

Tune these to your own serving stack before trusting any ranking they produce.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["CostModel", "DEFAULT_COSTS", "speedup"]


@dataclass(frozen=True)
class CostModel:
    """Relative cost constants, in units of one target forward pass."""

    # One batched verification pass over a straight-line draft.
    target_forward: float = 1.0

    # Marginal verification cost of each candidate-tree node beyond the
    # straight-line path. Wider trees cover more continuations but make the
    # verification pass longer and its attention mask bigger.
    tree_node: float = 0.02

    # Per-token drafting cost for a separate small model (params ratio).
    two_model_per_token: float = 0.02

    # Per-token drafting cost for a trained lightweight head.
    head_per_token: float = 0.01

    # One parallel sweep through Medusa's heads.
    medusa_sweep: float = 0.02

    # One refinement pass of a diffusion drafting head.
    diffusion_step: float = 0.02

    def verification_cost(self, n_nodes: int, path_length: int) -> float:
        """Cost of the target pass that scores ``n_nodes`` drafted positions."""
        extra = max(0, int(n_nodes) - int(path_length))
        return self.target_forward + self.tree_node * extra


DEFAULT_COSTS = CostModel()


def speedup(tokens_emitted: int, total_cost: float) -> float:
    """Speedup over plain autoregressive decoding.

    The baseline emits exactly one token per target forward pass, so producing
    ``tokens_emitted`` tokens costs ``tokens_emitted`` units. Anything the
    speculative run spends -- drafting plus verification -- goes in the
    denominator.
    """
    if total_cost <= 0.0:
        return float("inf")
    return float(tokens_emitted) / float(total_cost)
