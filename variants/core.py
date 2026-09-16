"""Deterministic primitives shared by every drafting variant.

Nothing in this package is a real neural network. The subject of this project is
the *control flow* of draft-and-verify decoding, so the "model" is a reproducible
hash-based function that behaves like a language model in the three ways that
matter for this comparison:

* it is deterministic given a context, so every experiment replays exactly;
* it has a peaked next-token distribution whose sharpness is set by temperature;
* it exposes an internal feature vector that a drafter can try to predict, which
  is what separates feature-space drafting from token-space drafting.

Everything is standard-library Python and runs on a laptop CPU.
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Sequence


def hash_floats(key: object, n: int, salt: str) -> List[float]:
    """Return ``n`` reproducible floats in ``[0, 1)`` derived from key and salt.

    This stands in for "some fixed set of learned weights". The only properties
    relied on are determinism and lack of structure between different salts.
    """
    out: List[float] = []
    counter = 0
    base = hashlib.sha256(f"{salt}|{key!r}".encode("utf-8")).digest()
    while len(out) < n:
        block = hashlib.sha256(base + counter.to_bytes(4, "big")).digest()
        for i in range(0, len(block), 4):
            if len(out) >= n:
                break
            out.append(int.from_bytes(block[i:i + 4], "big") / 4294967296.0)
        counter += 1
    return out


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    """Numerically stable softmax with a temperature knob."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [x / temperature for x in logits]
    peak = max(scaled)
    exps = [math.exp(x - peak) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def argmax(values: Sequence[float]) -> int:
    """Index of the largest value, ties broken by lowest index."""
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best]:
            best = i
    return best


def top_k(values: Sequence[float], k: int) -> List[int]:
    """Indices of the ``k`` largest values, highest first."""
    k = max(1, min(k, len(values)))
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    return order[:k]


def sample(dist: Sequence[float], u: float) -> int:
    """Inverse-CDF sample from ``dist`` using a uniform draw ``u`` in [0, 1)."""
    acc = 0.0
    for i, p in enumerate(dist):
        acc += p
        if u < acc:
            return i
    return len(dist) - 1


def lerp(a: Sequence[float], b: Sequence[float], t: float) -> List[float]:
    """Linear interpolation from ``a`` (t=0) to ``b`` (t=1)."""
    return [(1.0 - t) * x + t * y for x, y in zip(a, b)]


def normalize(weights: Sequence[float]) -> List[float]:
    """Scale non-negative weights to sum to one, falling back to uniform."""
    total = sum(weights)
    if total <= 0.0:
        n = max(1, len(weights))
        return [1.0 / n] * len(weights)
    return [w / total for w in weights]
