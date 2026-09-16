"""The target model: the expensive model whose output distribution must be preserved.

The model is factored the way a real transformer is, because the drafting
variants attach at different points in that factorization:

    context  ->  feature(context)  ->  head(feature, context)  ->  next-token distribution
                 ^ second-to-top-layer hidden state             ^ the LM head

* A two-model drafter ignores this factorization and approximates the final
  distribution with a different set of weights.
* Feature-space drafting predicts ``feature`` for the next position and reuses
  this model's own ``head``.
* Extra decoding heads read the *current* feature and predict several positions
  ahead from it.
* Early-exit drafting runs a prefix of the layers, which produces a partially
  formed feature, and sends that through the same head.

Two knobs shape how hard a workload is to draft for:

``determinism``
    How much of the next-token decision is already fixed by the visible context
    rather than by the model's deeper computation. Low-temperature code
    generation sits at the high end: the context alone almost settles the next
    token, so an imperfect draft still agrees. Open-ended writing sits at the low
    end, where the decision rests on the part of the computation a drafter has to
    approximate. This is the knob that moves acceptance rates.

``temperature``
    The usual softmax temperature. It changes the shape of the distribution and
    therefore matters under sampling verification, but note that it cannot change
    an argmax, so it has no effect on greedy acceptance. That asymmetry is real
    and worth keeping visible rather than papering over.

``early_feature`` models a partially formed hidden state by interpolating
between a shallow feature (which only sees the most recent token) and the full
feature (which sees the whole context window). Running more layers moves the
state toward the full feature, which is why early exits get better as the exit
layer moves deeper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

from .core import argmax, hash_floats, lerp, softmax

CONTEXT_WINDOW = 4
"""How many trailing tokens the full feature depends on."""


@dataclass
class TargetModel:
    """A deterministic stand-in for the large model being accelerated."""

    vocab_size: int = 32
    feature_dim: int = 8
    temperature: float = 0.7
    determinism: float = 0.5
    logit_scale: float = 8.0
    bias_scale: float = 8.0
    n_layers: int = 32
    seed: str = "target"
    _head: List[List[float]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        self._head = [
            [w - 0.5 for w in hash_floats(v, self.feature_dim, self.seed + "/head")]
            for v in range(self.vocab_size)
        ]

    # -- internal states ---------------------------------------------------

    def feature(self, context: Sequence[int]) -> List[float]:
        """Second-to-top-layer hidden state after running every layer."""
        key = tuple(context[-CONTEXT_WINDOW:])
        return [2.0 * w - 1.0 for w in hash_floats(key, self.feature_dim, self.seed + "/feat")]

    def shallow_feature(self, context: Sequence[int]) -> List[float]:
        """State an early layer can produce: it has only integrated the last token."""
        key = tuple(context[-1:])
        return [2.0 * w - 1.0 for w in hash_floats(key, self.feature_dim, self.seed + "/shallow")]

    def early_feature(self, context: Sequence[int], layer_fraction: float) -> List[float]:
        """Hidden state after running ``layer_fraction`` of the stack."""
        t = min(1.0, max(0.0, layer_fraction))
        return lerp(self.shallow_feature(context), self.feature(context), t)

    # -- output ------------------------------------------------------------

    def context_bias(self, context: Sequence[int]) -> List[float]:
        """The part of the decision the context settles on its own.

        Both the target and any drafter see the same context, so both compute
        this term identically. Only the feature term has to be approximated,
        which is why raising ``determinism`` raises every drafter's acceptance
        rate without changing a single thing about the drafters.
        """
        key = tuple(context[-CONTEXT_WINDOW:])
        raw = hash_floats(key, self.vocab_size, self.seed + "/bias")
        weight = self.bias_scale * min(1.0, max(0.0, self.determinism))
        return [weight * (2.0 * w - 1.0) for w in raw]

    def head(self, feature: Sequence[float], context: Sequence[int]) -> List[float]:
        """Shared LM head. Every variant that drafts in feature space reuses this."""
        bias = self.context_bias(context)
        logits = [
            self.logit_scale * sum(w * x for w, x in zip(row, feature)) + b
            for row, b in zip(self._head, bias)
        ]
        return softmax(logits, self.temperature)

    def distribution(self, context: Sequence[int]) -> List[float]:
        """Next-token distribution after a full forward pass."""
        return self.head(self.feature(context), context)

    def early_distribution(self, context: Sequence[int], layer_fraction: float) -> List[float]:
        """Next-token distribution read off an intermediate layer."""
        return self.head(self.early_feature(context, layer_fraction), context)

    # -- helpers -----------------------------------------------------------

    def greedy_continuation(self, context: Sequence[int], length: int) -> List[int]:
        """The tokens a plain greedy decode would emit, one expensive pass each.

        This is the reference the accelerated decoders must reproduce, and it is
        also what the benchmark uses to parameterise how close each drafter is
        to the target. A drafter never receives these tokens as its own output.
        """
        ctx = list(context)
        out: List[int] = []
        for _ in range(max(0, length)):
            token = argmax(self.distribution(ctx))
            out.append(token)
            ctx.append(token)
        return out
