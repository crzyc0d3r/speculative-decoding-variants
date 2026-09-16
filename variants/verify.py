"""Verification: the step that makes drafting safe.

Draft tokens never reach the output without verification from the target model.
The verifier checks the whole draft in one parallel pass, keeps the accepted
prefix, and corrects the first mismatch.

Suppose the drafter proposes five tokens. If the target accepts the first three
and rejects the fourth, the first three move to the output, the target supplies
the replacement at position four, and the rest of the draft is discarded. When
all five are accepted, the verifier adds one more token from the same pass, so
the sequence advances by six tokens after a single target run.

Two rules are implemented:

``verify_greedy``
    For greedy decoding, verification is an equality test: does the drafted
    token match what the target would have produced? This also handles candidate
    trees, where a level is accepted if *any* of its candidates match.

``verify_sampling``
    Sampling needs an acceptance and correction rule based on both
    distributions. A drafted token from ``q`` is kept with probability
    ``min(1, p/q)``; on rejection the replacement is drawn from the normalised
    residual ``max(0, p - q)``. That combination leaves the target's own
    distribution unchanged, so acceleration does not alter the result.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence

from .core import argmax, normalize, sample
from .target import TargetModel


@dataclass
class VerificationResult:
    """What one draft-and-verify cycle produced."""

    tokens: List[int]
    """Tokens committed to the output, including the correction or bonus token."""

    matched: int
    """How many drafted positions the target agreed with."""

    drafted: int
    """How many positions were proposed."""

    @property
    def advance(self) -> int:
        """Tokens gained from one target pass. Always at least one."""
        return len(self.tokens)

    @property
    def acceptance_rate(self) -> float:
        if self.drafted == 0:
            return 0.0
        return self.matched / self.drafted


def verify_greedy(target: TargetModel, context: Sequence[int],
                  levels: Sequence[Sequence[int]]) -> VerificationResult:
    """Verify a linear draft or a candidate tree against greedy decoding."""
    ctx = list(context)
    committed: List[int] = []
    matched = 0
    for level in levels:
        true_token = argmax(target.distribution(ctx))
        committed.append(true_token)
        ctx.append(true_token)
        if true_token in level:
            matched += 1
        else:
            # First mismatch: the target's own token stands as the correction
            # and the remainder of the draft is discarded.
            return VerificationResult(tokens=committed, matched=matched, drafted=len(levels))
    # Every position was accepted, so the same pass yields one bonus token.
    committed.append(argmax(target.distribution(ctx)))
    return VerificationResult(tokens=committed, matched=matched, drafted=len(levels))


def verify_sampling(target: TargetModel, context: Sequence[int],
                    levels: Sequence[Sequence[int]],
                    draft_dists: Sequence[Sequence[float]],
                    rng: random.Random) -> VerificationResult:
    """Verify a linear draft under sampling, preserving the target's distribution."""
    if len(levels) != len(draft_dists):
        raise ValueError("one draft distribution is required per drafted position")
    ctx = list(context)
    committed: List[int] = []
    matched = 0
    for level, q in zip(levels, draft_dists):
        if len(level) != 1:
            raise ValueError("sampling verification expects a linear draft")
        token = level[0]
        p = target.distribution(ctx)
        q_tok = q[token] if q[token] > 1e-12 else 1e-12
        if rng.random() < min(1.0, p[token] / q_tok):
            matched += 1
            committed.append(token)
            ctx.append(token)
            continue
        residual = [pi - qi for pi, qi in zip(p, q)]
        positive = [r if r > 0.0 else 0.0 for r in residual]
        replacement = sample(normalize(positive) if sum(positive) > 0.0 else p, rng.random())
        committed.append(replacement)
        return VerificationResult(tokens=committed, matched=matched, drafted=len(levels))
    committed.append(sample(target.distribution(ctx), rng.random()))
    return VerificationResult(tokens=committed, matched=matched, drafted=len(levels))
