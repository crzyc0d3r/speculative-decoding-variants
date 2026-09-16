"""The five drafting strategies.

Verification is identical everywhere (see :mod:`specdec.verification`). What
separates the variants is where the draft comes from, and each choice trades
fidelity against drafting latency in a different shape:

===================  ==================================  =========================
Variant              Draft source                        Drafting cost for k tokens
===================  ==================================  =========================
Two-model            A separate small LM, autoregressive  k x drafter pass
EAGLE                A head on the target's penultimate   k x head pass
                     hidden state, autoregressive
Medusa               N parallel heads on one hidden       1 x head sweep
                     state, no cross-conditioning
Self-speculative     The target's own first N layers      k x exit_fraction
(LayerSkip-style)
Diffusion (DFlash)   A diffusion head refining a whole    refine_steps (k-independent)
                     block in parallel
===================  ==================================  =========================

Two structural facts fall out of that table and drive every result the
simulator produces.

1. **Conditioning quality.** Two-model, EAGLE and self-speculation draft
   *autoregressively*, so token ``j`` is conditioned on tokens ``1..j-1`` and
   its quality does not decay with depth. Medusa's heads all fire from the same
   hidden state, so head 3 cannot know what head 2 chose; its accuracy decays
   with depth, which is exactly why Medusa needs a candidate tree to claw back
   coverage. Diffusion drafting sits in between: refinement steps let positions
   see each other, so the decay is gentler than Medusa's but still present.

2. **Cost shape.** Only Medusa and diffusion have drafting cost that is *flat*
   in ``k``. For everyone else, proposing more tokens costs proportionally
   more, so there is an interior optimum for ``gamma`` -- push it too far and
   the drafting bill outruns the tokens you gain. ``examples/run_comparison.py``
   sweeps ``gamma`` to show that curve.

Fidelity numbers here are *modelling choices*, not measurements. They are set
so that each variant lands in the regime its literature describes. Change them
and the ranking changes -- that is the intended use of this code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cost_model import DEFAULT_COSTS, CostModel
from .toy_lm import ApproximateLM, ToyLM, pseudo_logits, softmax
from .verification import sample_from

__all__ = [
    "Draft",
    "Drafter",
    "TwoModelDrafter",
    "EagleDrafter",
    "MedusaDrafter",
    "SelfSpeculativeDrafter",
    "DiffusionDrafter",
    "build_all",
]


@dataclass
class Draft:
    """One proposal handed to the verifier."""

    tokens: list[int]
    """The straight-line draft path (top choice at each depth)."""

    dists: list[np.ndarray]
    """The drafter's distribution at each depth. Needed by speculative
    sampling, which compares q against p; unused by the greedy rule."""

    cost: float
    """Relative latency spent producing this draft (target pass = 1.0)."""

    n_nodes: int
    """Positions the verifier must score. Equals ``len(tokens)`` for a
    straight-line draft, and more for a candidate tree."""

    candidates: list[list[int]] | None = None
    """Per-depth candidate sets, for tree verification. ``None`` means this is
    a straight-line draft and ``verify_linear`` applies."""

    supports_sampling: bool = True
    """False for tree drafters, which this project verifies greedily only."""


class Drafter:
    """Common interface. Subclasses implement :meth:`draft`."""

    name: str = "drafter"
    description: str = ""

    def __init__(self, target: ToyLM, costs: CostModel = DEFAULT_COSTS):
        self.target = target
        self.costs = costs

    def draft(
        self,
        prefix,
        gamma: int,
        temperature: float = 1.0,
        rng: np.random.Generator | None = None,
        greedy: bool = True,
    ) -> Draft:
        raise NotImplementedError

    def _pick(self, dist, rng, greedy: bool) -> int:
        """Greedy takes the arg-max; speculative sampling requires x ~ q."""
        if greedy:
            return int(np.argmax(dist))
        return sample_from(rng, dist)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(name={self.name!r})"


class _AutoregressiveDrafter(Drafter):
    """Shared body for the drafters that extend their own draft one token at a
    time. Each step re-reads the (approximate) model at the extended prefix, so
    quality does not decay with depth -- only latency accumulates."""

    def __init__(self, target, lm, per_token_cost: float, costs=DEFAULT_COSTS):
        super().__init__(target, costs)
        self.lm = lm
        self.per_token_cost = float(per_token_cost)

    def draft(self, prefix, gamma, temperature=1.0, rng=None, greedy=True) -> Draft:
        if rng is None:
            rng = np.random.default_rng(0)
        tokens: list[int] = []
        dists: list[np.ndarray] = []
        for _ in range(int(gamma)):
            q = self.lm.dist(list(prefix) + tokens, temperature)
            tokens.append(self._pick(q, rng, greedy))
            dists.append(q)
        return Draft(
            tokens=tokens,
            dists=dists,
            cost=self.per_token_cost * int(gamma),
            n_nodes=int(gamma),
        )


class TwoModelDrafter(_AutoregressiveDrafter):
    """The original setup: a small model from the same family drafts, the
    target verifies.

    Still the first thing to try. The target is untouched, most inference
    stacks already expose it (Hugging Face calls it ``assistant_model``), and
    it needs no training. The costs are a second set of weights, a second KV
    cache, and a tokenizer that has to line up with the target's.

    ``fidelity`` stands in for drafter size. Raising it raises the acceptance
    rate *and* ``per_token_cost`` -- the tension that makes a bigger drafter
    sometimes lose. ``examples/run_comparison.py`` reproduces that inversion.
    """

    name = "two-model"
    description = "Separate small draft model, autoregressive"

    def __init__(
        self,
        target: ToyLM,
        fidelity: float = 0.74,
        per_token_cost: float | None = None,
        seed: int = 11,
        costs: CostModel = DEFAULT_COSTS,
    ):
        lm = ApproximateLM(target, fidelity=fidelity, seed=seed, tag=1)
        super().__init__(
            target,
            lm,
            costs.two_model_per_token if per_token_cost is None else per_token_cost,
            costs,
        )
        self.fidelity = lm.fidelity


class EagleDrafter(_AutoregressiveDrafter):
    """EAGLE: draft from the target's own penultimate hidden state.

    Rather than train a whole second model to imitate the target, EAGLE trains
    a small head that predicts the target's *second-to-top-layer feature* for
    the next position, then pushes that predicted feature through the target's
    existing LM head to get a token. Because different tokens can produce
    similar hidden states, the head is also fed the token sequence shifted
    forward by one position, which disambiguates the feature it is asked to
    predict.

    Two consequences, both modelled here: fidelity is *higher* than a
    comparable standalone drafter (the signal comes from inside the target
    rather than from an independently trained approximation), and there is no
    tokenizer mismatch to manage, because the head lives in the target's own
    token space. Drafting stays autoregressive, so cost still scales with k --
    just with a much smaller constant.

    The catch is coupling: the head is trained for one specific target, so the
    checkpoint and the serving engine have to be versioned together.
    """

    name = "eagle"
    description = "Feature-prediction head on the target's penultimate layer"

    def __init__(
        self,
        target: ToyLM,
        fidelity: float = 0.88,
        per_token_cost: float | None = None,
        seed: int = 22,
        costs: CostModel = DEFAULT_COSTS,
    ):
        lm = ApproximateLM(target, fidelity=fidelity, seed=seed, tag=2)
        super().__init__(
            target,
            lm,
            costs.head_per_token if per_token_cost is None else per_token_cost,
            costs,
        )
        self.fidelity = lm.fidelity


class MedusaDrafter(Drafter):
    """Medusa: several small heads predicting different offsets in parallel.

    Head ``j`` predicts the token ``j`` positions ahead, and all heads fire
    from the *same* hidden state in a single pass. That makes drafting flat in
    ``k`` -- the whole appeal -- but it also means head 3 cannot condition on
    what head 2 chose, so the heads' guesses do not always compose into a
    coherent sequence.

    Modelled as a fidelity that decays geometrically with depth
    (``head_fidelity * decay ** j``) while the *drafting cost is paid once*.

    The tree is how Medusa recovers. Each head offers its top ``width`` tokens
    instead of one, and tree attention lets the target score all of them in a
    single pass; the accepted prefix is the longest run where the target's own
    choice appears among that depth's candidates. Width is therefore the main
    serving control: wider trees cover more continuations and make the
    verification pass more expensive (``CostModel.tree_node``).

    Real implementations use a hand-tuned *sparse* tree rather than a full
    ``width ** gamma`` expansion; ``n_nodes = gamma * width`` mirrors that.
    """

    name = "medusa"
    description = "Parallel prediction heads + candidate tree"

    def __init__(
        self,
        target: ToyLM,
        head_fidelity: float = 0.86,
        decay: float = 0.88,
        width: int = 3,
        sweep_cost: float | None = None,
        seed: int = 33,
        costs: CostModel = DEFAULT_COSTS,
    ):
        super().__init__(target, costs)
        self.head_fidelity = float(np.clip(head_fidelity, 0.0, 1.0))
        self.decay = float(decay)
        self.width = max(1, min(int(width), int(target.vocab_size)))
        self.sweep_cost = costs.medusa_sweep if sweep_cost is None else float(sweep_cost)
        self.seed = int(seed)

    def _head_dist(self, prefix, path, depth: int, temperature: float) -> np.ndarray:
        """Distribution from the head that predicts ``depth`` positions ahead.

        The *signal* is read at the position actually being drafted. In a real
        candidate tree each node is scored in the target's context for its own
        branch, so a head's prediction has to be about that position -- reading
        it at the base prefix instead would make every head past the first pure
        noise.

        What the head genuinely does not get is the benefit of having seen the
        intervening tokens: its *error* term is keyed on the base prefix alone,
        and ``decay`` shrinks the signal with depth. That is the modelled cost
        of heads that cannot condition on each other.

        Approximation: ``path`` is the head's own top-1 continuation rather
        than a full branch enumeration, so this collapses the tree to one path
        for conditioning purposes while still offering ``width`` candidates per
        depth to the verifier.
        """
        fidelity = self.head_fidelity * (self.decay ** depth)
        base = self.target.logits(list(prefix) + list(path))
        noise = pseudo_logits(
            self.target.vocab_size,
            self.seed,
            prefix,
            self.target.context_order,
            tag=100 + depth,
        )
        return softmax(fidelity * base + (1.0 - fidelity) * noise, temperature)

    def draft(self, prefix, gamma, temperature=1.0, rng=None, greedy=True) -> Draft:
        gamma = int(gamma)
        tokens: list[int] = []
        dists: list[np.ndarray] = []
        candidates: list[list[int]] = []

        for depth in range(gamma):
            q = self._head_dist(prefix, tokens, depth, temperature)
            top = np.argsort(q)[::-1][: self.width]
            candidates.append([int(t) for t in top])
            tokens.append(int(top[0]))
            dists.append(q)

        return Draft(
            tokens=tokens,
            dists=dists,
            cost=self.sweep_cost,  # flat in gamma: one parallel sweep
            n_nodes=gamma * self.width,
            candidates=candidates,
            supports_sampling=False,
        )


class SelfSpeculativeDrafter(_AutoregressiveDrafter):
    """Self-speculation / LayerSkip: the target drafts for itself by exiting
    early.

    A deep model refines its prediction layer by layer, and for easy tokens the
    first handful of layers have already settled the answer. So run only the
    first ``exit_fraction`` of the stack to draft, then let the full stack
    verify. Drafter and verifier share weights, vocabulary, activations and
    part of the computation -- there is no second model to download, no head to
    train, and no extra KV cache.

    The price is in the cost column: a draft token costs
    ``exit_fraction`` of a full target pass, one or two orders of magnitude
    more than a tiny head. That is why self-speculation reports the most modest
    speedups of the five even at healthy acceptance rates.

    Fidelity is modelled with a saturating curve,
    ``f_max * x / (x + half)``, so that exiting at ~15-20% of layers already
    recovers most of the achievable quality -- the observed behaviour that
    makes the idea work at all.

    One real-world caveat the cost model cannot express: an arbitrary
    pretrained checkpoint does *not* have usable early exits. LayerSkip trains
    for them with layer dropout and an early-exit loss. Treat this as a
    decision made before deployment, not an optimisation applied afterwards.
    """

    name = "self-speculative"
    description = "Early exit from the target's own first N layers"

    def __init__(
        self,
        target: ToyLM,
        exit_fraction: float = 0.18,
        f_max: float = 0.95,
        half: float = 0.05,
        seed: int = 44,
        costs: CostModel = DEFAULT_COSTS,
    ):
        self.exit_fraction = float(np.clip(exit_fraction, 1e-6, 1.0))
        fidelity = f_max * self.exit_fraction / (self.exit_fraction + half)
        lm = ApproximateLM(target, fidelity=fidelity, seed=seed, tag=4)
        super().__init__(target, lm, self.exit_fraction, costs)
        self.fidelity = lm.fidelity


class DiffusionDrafter(Drafter):
    """Diffusion drafting (DFlash-style): propose the whole block at once.

    Every other variant still drafts *autoregressively* -- smaller or cheaper,
    but one token after another. A diffusion head instead starts from a block
    of noise and refines all positions together over a fixed number of steps,
    so proposing 16 tokens costs the same as proposing 4. Drafting cost stops
    scaling with ``k`` altogether, which is the property none of the others
    have.

    As with EAGLE, the head is conditioned on the target's hidden states rather
    than trained standalone. Verification is completely unchanged.

    Modelled with two curves: fidelity rises with ``refine_steps`` and
    saturates (``f_max * (1 - (1 - step_gain) ** steps)``), and decays mildly
    with depth, since even joint refinement gets less certain further out.
    Cost is ``refine_steps * diffusion_step`` -- independent of ``gamma``.
    """

    name = "diffusion"
    description = "Diffusion head drafting a whole block in parallel"

    def __init__(
        self,
        target: ToyLM,
        refine_steps: int = 3,
        step_gain: float = 0.45,
        f_max: float = 0.90,
        decay: float = 0.95,
        step_cost: float | None = None,
        seed: int = 55,
        costs: CostModel = DEFAULT_COSTS,
    ):
        super().__init__(target, costs)
        self.refine_steps = max(1, int(refine_steps))
        self.step_gain = float(np.clip(step_gain, 0.0, 1.0))
        self.f_max = float(np.clip(f_max, 0.0, 1.0))
        self.decay = float(decay)
        self.step_cost = costs.diffusion_step if step_cost is None else float(step_cost)
        self.seed = int(seed)
        self.base_fidelity = self.f_max * (
            1.0 - (1.0 - self.step_gain) ** self.refine_steps
        )

    def _block_dist(self, prefix, path, depth: int, temperature: float) -> np.ndarray:
        """Distribution for position ``depth`` of the refined block.

        As with Medusa, the signal is read at the position being drafted --
        otherwise every position past the first carries no information about
        what the verifier will score. The difference from Medusa is the decay:
        refinement steps let positions in the block see each other, so quality
        falls off more gently with depth, and ``base_fidelity`` rises with
        ``refine_steps``.
        """
        fidelity = self.base_fidelity * (self.decay ** depth)
        base = self.target.logits(list(prefix) + list(path))
        noise = pseudo_logits(
            self.target.vocab_size,
            self.seed,
            prefix,
            self.target.context_order,
            tag=200 + depth,
        )
        return softmax(fidelity * base + (1.0 - fidelity) * noise, temperature)

    def draft(self, prefix, gamma, temperature=1.0, rng=None, greedy=True) -> Draft:
        if rng is None:
            rng = np.random.default_rng(0)
        gamma = int(gamma)
        tokens: list[int] = []
        dists: list[np.ndarray] = []
        for depth in range(gamma):
            q = self._block_dist(prefix, tokens, depth, temperature)
            tokens.append(self._pick(q, rng, greedy))
            dists.append(q)
        return Draft(
            tokens=tokens,
            dists=dists,
            cost=self.step_cost * self.refine_steps,  # flat in gamma
            n_nodes=gamma,
        )


def build_all(target: ToyLM, costs: CostModel = DEFAULT_COSTS) -> list[Drafter]:
    """The five variants with their default settings, in article order."""
    return [
        TwoModelDrafter(target, costs=costs),
        EagleDrafter(target, costs=costs),
        MedusaDrafter(target, costs=costs),
        SelfSpeculativeDrafter(target, costs=costs),
        DiffusionDrafter(target, costs=costs),
    ]
