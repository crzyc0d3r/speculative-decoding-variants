"""Deterministic synthetic language models.

The whole point of this module is to make the speculative decoding loop
*runnable on a laptop CPU with no downloads*. Real speculative decoding needs
two sets of transformer weights and a GPU; that makes the accept/reject
algorithm and the variant tradeoffs hard to poke at interactively.

So we replace "a language model" with the only thing the speculative decoding
algorithm actually consumes: a function from a token prefix to a probability
distribution over the vocabulary. Everything downstream (verification,
drafting, cost accounting) is then the real algorithm operating on real
distributions.

Two classes:

* ``ToyLM``          -- the *target* model. Pseudo-random but fully
                        deterministic: the same prefix always yields the same
                        logits.
* ``ApproximateLM``  -- a *drafter's* view of a target. Its logits are a convex
                        blend of the target's logits and an independent random
                        signal. The blend weight is ``fidelity``:
                        ``1.0`` reproduces the target exactly (100% acceptance)
                        and ``0.0`` is pure noise (acceptance at chance level).

``fidelity`` is the single knob that stands in for "how good is my drafter".
Every variant in :mod:`specdec.drafters` is expressed as some combination of a
fidelity curve and a cost curve.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

__all__ = ["softmax", "pseudo_logits", "ToyLM", "ApproximateLM"]


# A 32-bit linear congruential mix. Used instead of Python's ``hash`` so that
# results are reproducible across processes and platforms (``hash`` is salted
# for str/bytes and its tuple behaviour is an implementation detail).
_LCG_MULT = 1103515245
_LCG_ADD = 12345
_MASK32 = 0xFFFFFFFF
_TAG_MIX = 2654435761  # Knuth's 32-bit golden-ratio constant


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with a temperature.

    ``temperature <= 0`` is treated as the greedy limit and returns a one-hot
    vector on the arg-max, which keeps callers from having to special-case it.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if temperature <= 0.0:
        out = np.zeros_like(logits)
        out[int(np.argmax(logits))] = 1.0
        return out
    z = logits / float(temperature)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


@lru_cache(maxsize=1 << 17)
def _logits_for_state(vocab_size: int, state: int) -> np.ndarray:
    """Materialise (and memoise) the logit vector for one mixed state.

    The returned array is marked read-only. Nothing in this package mutates
    logits in place -- every consumer builds a new array -- so sharing one
    cached vector between callers is safe and keeps the simulator fast enough
    to run a Monte Carlo sweep in seconds.
    """
    arr = np.random.default_rng(state).normal(size=vocab_size)
    arr.setflags(write=False)
    return arr


def pseudo_logits(
    vocab_size: int,
    seed: int,
    prefix,
    context_order: int,
    tag: int = 0,
) -> np.ndarray:
    """Deterministic logits for ``prefix``, keyed by ``(seed, tag, prefix tail)``.

    Only the last ``context_order`` tokens matter, which makes the toy model a
    finite-order Markov source. ``tag`` lets one caller derive several
    independent logit streams from a single seed (Medusa uses one per head).
    """
    h = (int(seed) ^ ((int(tag) * _TAG_MIX) & _MASK32)) & _MASK32
    tail = list(prefix)[-context_order:] if context_order > 0 else []
    for token in tail:
        h = (h * _LCG_MULT + int(token) + _LCG_ADD) & _MASK32
    return _logits_for_state(int(vocab_size), h)


class ToyLM:
    """The target model: a deterministic finite-order pseudo-random source."""

    def __init__(self, vocab_size: int = 64, context_order: int = 3, seed: int = 0):
        if vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        self.vocab_size = int(vocab_size)
        self.context_order = int(context_order)
        self.seed = int(seed)

    def logits(self, prefix) -> np.ndarray:
        return pseudo_logits(
            self.vocab_size, self.seed, prefix, self.context_order, tag=0
        )

    def dist(self, prefix, temperature: float = 1.0) -> np.ndarray:
        return softmax(self.logits(prefix), temperature)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"ToyLM(vocab_size={self.vocab_size}, "
            f"context_order={self.context_order}, seed={self.seed})"
        )


class ApproximateLM:
    """A drafter's approximation of ``target``.

    ``logits = fidelity * target_logits + (1 - fidelity) * independent_noise``

    Blending happens in *logit* space, not probability space. That matters:
    it means the approximation stays a plausible model at every temperature,
    rather than collapsing to the target whenever the temperature is low.
    """

    def __init__(
        self,
        target: ToyLM,
        fidelity: float = 0.8,
        seed: int = 1_234_567,
        tag: int = 0,
    ):
        self.target = target
        self.fidelity = float(np.clip(fidelity, 0.0, 1.0))
        self.seed = int(seed)
        self.tag = int(tag)

    def logits(self, prefix) -> np.ndarray:
        base = self.target.logits(prefix)
        if self.fidelity >= 1.0:
            return base
        noise = pseudo_logits(
            self.target.vocab_size,
            self.seed,
            prefix,
            self.target.context_order,
            tag=self.tag + 1,
        )
        return self.fidelity * base + (1.0 - self.fidelity) * noise

    def dist(self, prefix, temperature: float = 1.0) -> np.ndarray:
        return softmax(self.logits(prefix), temperature)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ApproximateLM(fidelity={self.fidelity:.3f}, seed={self.seed})"
