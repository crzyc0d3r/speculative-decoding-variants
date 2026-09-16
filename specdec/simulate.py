"""Drive the draft/verify loop and measure it.

One iteration:

1. The drafter proposes ``gamma`` tokens (cost depends on the variant).
2. The target scores them in one batched pass (cost 1.0, plus tree nodes).
3. The longest correct prefix is accepted; one more token -- the correction for
   the first rejection, or the free bonus when nothing was rejected -- is
   always emitted.

So the sequence advances by ``accepted + 1`` tokens per target pass, and the
worst case still emits one token, exactly matching plain decoding.

The headline metric is :attr:`Result.tokens_per_cost`: tokens produced per unit
of work, where plain autoregressive decoding scores 1.0 by definition. That is
the "accepted tokens per target-model pass, after drafting and verification
overhead" figure -- the only one that survives contact with a real serving
stack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cost_model import DEFAULT_COSTS, CostModel, speedup
from .drafters import Drafter
from .toy_lm import ToyLM
from .verification import verify_linear, verify_tree

__all__ = ["Result", "run", "sweep_gamma"]


@dataclass
class Result:
    """Outcome of one simulated generation run."""

    name: str
    tokens_emitted: int
    target_passes: int
    tokens_proposed: int
    tokens_accepted: int
    draft_cost: float
    verify_cost: float
    gamma: int
    temperature: float
    greedy: bool
    """Which rule actually ran, not which was requested -- a tree drafter
    forces greedy even when sampling was asked for."""

    forced_greedy: bool = False
    """True when sampling was requested but the drafter only supports greedy
    tree verification, so the run fell back."""

    @property
    def total_cost(self) -> float:
        return self.draft_cost + self.verify_cost

    @property
    def acceptance_rate(self) -> float:
        """Fraction of proposed draft tokens the target kept."""
        if self.tokens_proposed == 0:
            return 0.0
        return self.tokens_accepted / self.tokens_proposed

    @property
    def tokens_per_pass(self) -> float:
        """Tokens emitted per target forward pass, ignoring drafting cost.
        Flattering, and the number people usually quote."""
        if self.target_passes == 0:
            return 0.0
        return self.tokens_emitted / self.target_passes

    @property
    def tokens_per_cost(self) -> float:
        """Tokens emitted per unit of total work. Baseline decoding = 1.0.
        This is the number that decides deployment."""
        return speedup(self.tokens_emitted, self.total_cost)

    @property
    def draft_cost_share(self) -> float:
        if self.total_cost <= 0:
            return 0.0
        return self.draft_cost / self.total_cost


def run(
    target: ToyLM,
    drafter: Drafter,
    n_tokens: int = 400,
    gamma: int = 5,
    temperature: float = 1.0,
    greedy: bool = True,
    seed: int = 0,
    prompt=(1, 2, 3),
    costs: CostModel = DEFAULT_COSTS,
) -> Result:
    """Generate at least ``n_tokens`` tokens and report the economics.

    ``greedy=False`` runs speculative *sampling*, which preserves the target's
    output distribution exactly. Tree drafters do not implement the sampling
    rule (see :func:`specdec.verification.verify_tree`) and fall back to greedy
    verification; the returned ``greedy`` flag records what actually ran.
    """
    rng = np.random.default_rng(seed)
    prefix = list(prompt)

    emitted = 0
    passes = 0
    proposed = 0
    accepted_total = 0
    draft_cost = 0.0
    verify_cost = 0.0

    forced_greedy = False

    while emitted < n_tokens:
        draft = drafter.draft(prefix, gamma, temperature, rng, greedy)

        # A tree drafter cannot run the sampling rule, so it forces greedy
        # verification; everything else honours the caller's choice.
        iteration_greedy = greedy or not draft.supports_sampling
        if iteration_greedy and not greedy:
            forced_greedy = True

        if draft.candidates is not None:
            accepted, correction, n_acc, _ = verify_tree(
                prefix, draft.candidates, target, temperature
            )
        else:
            accepted, correction, n_acc, _ = verify_linear(
                prefix,
                draft.tokens,
                draft.dists,
                target,
                temperature,
                rng,
                greedy=iteration_greedy,
            )

        prefix.extend(accepted)
        prefix.append(int(correction))

        emitted += len(accepted) + 1
        passes += 1
        proposed += len(draft.tokens)
        accepted_total += n_acc
        draft_cost += draft.cost
        verify_cost += costs.verification_cost(draft.n_nodes, len(draft.tokens))

    return Result(
        name=drafter.name,
        tokens_emitted=emitted,
        target_passes=passes,
        tokens_proposed=proposed,
        tokens_accepted=accepted_total,
        draft_cost=draft_cost,
        verify_cost=verify_cost,
        gamma=gamma,
        temperature=temperature,
        greedy=greedy or forced_greedy,
        forced_greedy=forced_greedy,
    )


def sweep_gamma(
    target: ToyLM,
    drafter: Drafter,
    gammas=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16),
    **kwargs,
) -> list[Result]:
    """Run the same drafter at several draft lengths.

    For drafters whose cost scales with ``gamma`` this traces out an interior
    optimum: more speculation buys more accepted tokens until the drafting bill
    outruns them. For Medusa and diffusion, whose drafting cost is flat, the
    curve keeps climbing until acceptance decay stops it instead.
    """
    return [run(target, drafter, gamma=g, **kwargs) for g in gammas]
