"""The number that actually matters.

Acceptance rate on its own is a misleading score. A drafter that agrees with the
target 90% of the time is not worth having if producing that draft costs almost
as much as running the target. The figure to optimise is *accepted tokens per
target-model pass, after accounting for drafting time and verification
overhead*, which is what this module computes.

Verification is not quite free either. A linear draft of ``k`` tokens is checked
in one pass, but a candidate tree makes the verifier score every node in the
tree, so wider trees buy coverage with attention work and temporary memory.
"""

from __future__ import annotations

from dataclasses import dataclass

from .drafters import Draft


@dataclass
class CostModel:
    """Costs in units of one full target forward pass."""

    target_pass: float = 1.0
    node_overhead: float = 0.02
    """Marginal verification cost of each extra candidate beyond the first."""

    batch_pressure: float = 0.0
    """How busy the GPU already is with other requests, from 0 to 1.

    Speculative decoding wins by turning a memory-bound decode step into a
    compute-bound one. Under heavy batching the step is already doing useful
    work for other sequences, so the relative gain shrinks even though the
    acceptance rate has not changed at all.
    """

    def verification_cost(self, nodes: int, path_length: int = 1) -> float:
        """Cost of the target pass that scores ``nodes`` drafted positions.

        A straight-line draft of ``k`` tokens is checked in ONE batched pass, so
        it costs ``target_pass`` and nothing more -- the overhead only starts
        once a candidate tree makes the verifier score branches it will throw
        away. ``path_length`` is the length of the accepted path (``k`` for a
        linear draft), so ``nodes - path_length`` is the genuinely extra work.

        Defaults to ``path_length=1`` so that a bare ``verification_cost(n)``
        still means "n candidates at a single position".
        """
        extra = max(0, nodes - path_length)
        return self.target_pass + self.node_overhead * extra

    def cycle_cost(self, draft: Draft) -> float:
        """Drafting plus one verification pass."""
        return draft.cost + self.verification_cost(draft.nodes, len(draft.levels))

    def speedup(self, advance: float, cycle_cost: float) -> float:
        """Throughput relative to plain autoregressive decoding.

        Plain decoding emits one token per target pass, so the baseline rate is
        ``1 / target_pass`` tokens per unit of compute. Batch pressure then
        attenuates whatever gain is left above that baseline.
        """
        if cycle_cost <= 0:
            raise ValueError("cycle cost must be positive")
        ideal = (advance / cycle_cost) * self.target_pass
        pressure = min(1.0, max(0.0, self.batch_pressure))
        return 1.0 + (ideal - 1.0) * (1.0 - pressure)


@dataclass
class VariantSummary:
    """Aggregated results for one variant over many cycles."""

    name: str
    blurb: str
    draft_length: int
    acceptance_rate: float
    mean_advance: float
    mean_draft_cost: float
    mean_verify_cost: float
    nodes: float
    memory_note: str

    @property
    def cycle_cost(self) -> float:
        return self.mean_draft_cost + self.mean_verify_cost

    def speedup(self, model: CostModel) -> float:
        return model.speedup(self.mean_advance, self.cycle_cost)
