"""The four ways of producing a draft.

Every speculative decoding scheme has the same two stages: draft several tokens
cheaply, then verify them with the target model in one parallel pass. What
separates the published variants is *where the draft comes from* and *what that
costs*, and that is what this module models.

Costs are expressed in units of one full target forward pass, because that is
the unit the final number is measured in: accepted tokens per target pass.

A note on fidelity knobs
------------------------
Each drafter takes a ``fidelity``-style parameter describing how close its
approximation is to the target. In a real system that number is an outcome of
training. Here it is an input, so the comparison can be run in a second on a CPU
and so each variant's *structural* properties (sequential vs parallel drafting,
extra weights vs shared weights, linear draft vs candidate tree) stay visible
instead of being buried under training noise. Sweep the knobs to see how the
ranking changes; that sensitivity is the actual lesson.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from .core import argmax, hash_floats, lerp, normalize, softmax, top_k
from .target import TargetModel


@dataclass
class Draft:
    """A proposal handed to the verifier.

    ``levels`` holds the candidate tokens at each draft depth. A linear draft has
    exactly one candidate per level; a candidate tree has several.
    """

    levels: List[List[int]]
    cost: float
    nodes: int
    dists: Optional[List[List[float]]] = None

    @property
    def length(self) -> int:
        return len(self.levels)

    @property
    def is_tree(self) -> bool:
        return any(len(level) > 1 for level in self.levels)


class Drafter:
    """Interface shared by the four variants."""

    name = "drafter"
    blurb = ""

    def draft(self, target: TargetModel, context: Sequence[int], k: int,
              oracle: Sequence[int]) -> Draft:
        raise NotImplementedError

    def memory_note(self) -> str:
        raise NotImplementedError


@dataclass
class TwoModelDrafter(Drafter):
    """A separate, smaller model drafts tokens autoregressively.

    This is the original formulation and the first setup worth testing: the
    target is untouched, and most inference stacks already support some form of
    assisted generation. The costs are a second set of weights, a second KV
    cache, and a drafter that must be cheap enough to justify its work while
    staying accurate enough to earn a useful acceptance rate.
    """

    alignment: float = 0.72
    cost_per_token: float = 0.14
    seed: str = "small-model"

    name = "two-model"
    blurb = "separate draft model, drafted token by token"

    def _own_distribution(self, target: TargetModel, context: Sequence[int]) -> List[float]:
        key = tuple(context[-4:])
        logits = [8.0 * (w - 0.5) for w in hash_floats(key, target.vocab_size, self.seed)]
        return softmax(logits, target.temperature)

    def draft(self, target: TargetModel, context: Sequence[int], k: int,
              oracle: Sequence[int]) -> Draft:
        ctx = list(context)
        levels: List[List[int]] = []
        dists: List[List[float]] = []
        a = min(1.0, max(0.0, self.alignment))
        for _ in range(k):
            own = self._own_distribution(target, ctx)
            aligned = target.distribution(ctx)
            q = normalize([(1.0 - a) * o + a * p for o, p in zip(own, aligned)])
            token = argmax(q)
            levels.append([token])
            dists.append(q)
            ctx.append(token)
        return Draft(levels=levels, cost=k * self.cost_per_token, nodes=k, dists=dists)

    def memory_note(self) -> str:
        return "second set of weights plus a second KV cache"


@dataclass
class FeatureDrafter(Drafter):
    """A light module predicts the target's own hidden state, then reuses its head.

    Dropping the independent draft language model removes a second vocabulary and
    a second set of weights. The module predicts the second-to-top-layer feature
    and converts it to tokens through the target's existing LM head, so the draft
    comes from the target's own internal representation rather than from another
    model's approximation of it.

    Feature prediction has an ambiguity problem: different tokens can produce
    similar hidden states. Feeding in the token sequence shifted forward by one
    position supplies the missing information. Set ``use_shifted_tokens`` to
    ``False`` to see what the prediction is worth without it.
    """

    fidelity: float = 0.88
    cost_per_token: float = 0.05
    use_shifted_tokens: bool = True
    ambiguity_penalty: float = 0.72

    name = "feature-drafting"
    blurb = "predict the target's hidden state, reuse its LM head"

    def effective_fidelity(self) -> float:
        f = min(1.0, max(0.0, self.fidelity))
        return f if self.use_shifted_tokens else f * self.ambiguity_penalty

    def draft(self, target: TargetModel, context: Sequence[int], k: int,
              oracle: Sequence[int]) -> Draft:
        ctx = list(context)
        levels: List[List[int]] = []
        dists: List[List[float]] = []
        f = self.effective_fidelity()
        for _ in range(k):
            predicted = lerp(target.shallow_feature(ctx), target.feature(ctx), f)
            q = target.head(predicted, ctx)
            token = argmax(q)
            levels.append([token])
            dists.append(q)
            ctx.append(token)
        return Draft(levels=levels, cost=k * self.cost_per_token, nodes=k, dists=dists)

    def memory_note(self) -> str:
        return "one small module trained against a specific target checkpoint"


@dataclass
class MultiHeadDrafter(Drafter):
    """Extra decoding heads predict several positions ahead from one model state.

    Every head runs from the same state, which makes drafting parallel: one pass
    produces the whole draft instead of ``k`` sequential steps. The price is that
    no head can condition on what another head predicted, so their individual
    guesses do not always combine into a consistent sequence. The fix is to keep
    several alternatives per position and arrange them into a candidate tree, so
    the target can verify multiple continuations in one pass and the verified
    branch decides the accepted prefix.

    Tree width is the main serving control: wider trees improve coverage while
    increasing verification work and temporary memory.
    """

    fidelity: float = 0.9
    decay: float = 0.78
    widths: Sequence[int] = (1, 2, 2, 3)
    cost_per_pass: float = 0.08

    name = "multi-head-tree"
    blurb = "parallel heads plus a candidate tree verified in one pass"

    def width_at(self, depth: int) -> int:
        if not self.widths:
            return 1
        if depth < len(self.widths):
            return max(1, self.widths[depth])
        return max(1, self.widths[-1])

    def draft(self, target: TargetModel, context: Sequence[int], k: int,
              oracle: Sequence[int]) -> Draft:
        levels: List[List[int]] = []
        nodes = 0
        running = 1
        for depth in range(k):
            # The head for this depth is evaluated at the position it predicts,
            # but its accuracy decays because it cannot see the tokens in between.
            ctx = list(context) + list(oracle[:depth])
            f = min(1.0, max(0.0, self.fidelity * (self.decay ** depth)))
            predicted = lerp(target.shallow_feature(ctx), target.feature(ctx), f)
            q = target.head(predicted, ctx)
            candidates = top_k(q, self.width_at(depth))
            levels.append(candidates)
            running *= len(candidates)
            nodes += running
        return Draft(levels=levels, cost=self.cost_per_pass, nodes=nodes, dists=None)

    def memory_note(self) -> str:
        return "extra heads on the target plus temporary memory for the tree"


@dataclass
class EarlyExitDrafter(Drafter):
    """The target drafts for itself: early layers propose, later layers verify.

    There is no second model and there are no extra heads. Drafting and
    verification share weights, vocabulary, activations, and part of the
    computation, which is why the drafting cost is discounted here: the early
    layers computed while drafting are reused by the verification pass instead
    of being recomputed.

    The catch is the checkpoint. Reliable early exits come from a training recipe
    with layer dropout and an early-exit loss, so this is a decision made before
    deployment rather than an optimisation applied afterwards to any model.
    """

    exit_fraction: float = 0.4
    reuse_credit: float = 0.6

    name = "early-exit"
    blurb = "shallow layers draft, deep layers verify, one set of weights"

    def cost_per_token(self) -> float:
        f = min(1.0, max(0.0, self.exit_fraction))
        credit = min(1.0, max(0.0, self.reuse_credit))
        return f * (1.0 - credit)

    def draft(self, target: TargetModel, context: Sequence[int], k: int,
              oracle: Sequence[int]) -> Draft:
        ctx = list(context)
        levels: List[List[int]] = []
        dists: List[List[float]] = []
        for _ in range(k):
            q = target.early_distribution(ctx, self.exit_fraction)
            token = argmax(q)
            levels.append([token])
            dists.append(q)
            ctx.append(token)
        return Draft(levels=levels, cost=k * self.cost_per_token(), nodes=k, dists=dists)

    def memory_note(self) -> str:
        return "no extra weights and no extra KV cache"


def default_drafters() -> List[Drafter]:
    """The four variants with the defaults used by the benchmark."""
    return [TwoModelDrafter(), FeatureDrafter(), MultiHeadDrafter(), EarlyExitDrafter()]
