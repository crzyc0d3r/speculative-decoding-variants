"""The verification half of speculative decoding.

Every variant differs only in *how the draft is produced*. What happens next is
always the same: the target model scores the drafted positions in one batched
forward pass, the longest correct prefix is accepted, the first wrong token is
replaced by the target's own token, and the rest of the draft is thrown away.

Two acceptance rules live here.

``verify_linear(..., greedy=True)``
    Accept token ``i`` iff it equals ``argmax`` of the target distribution at
    position ``i``. Simple, and exactly equivalent to greedy decoding with the
    target alone.

``verify_linear(..., greedy=False)``
    Speculative *sampling* (Leviathan et al. 2022; Chen et al. 2022). Accept a
    drafted token ``x ~ q`` with probability ``min(1, p(x) / q(x))``. On
    rejection, resample from the normalised residual ``max(0, p - q)``. This is
    the step that makes the whole thing worth doing: the emitted sequence is
    distributed *exactly* as if it had been sampled from the target model
    alone, no matter how bad the drafter is. A poor drafter costs throughput,
    never quality. ``tests/test_verification.py`` checks this empirically.

``verify_tree``
    Medusa-style verification. The drafter offers several candidate tokens per
    position instead of one, and tree attention lets the target score all of
    them in a single pass. Implemented for the greedy rule only -- see the note
    on that function.

Both functions return ``(accepted, correction, n_accepted, all_accepted)``.
``correction`` is a single extra token that is always emitted: it is the
target's replacement for the first rejected draft token, or -- when the whole
draft survived -- the free *bonus* token that the same forward pass already
computed. So one target pass advances the sequence by ``n_accepted + 1``
tokens, which is why a fully accepted draft of 5 yields 6 tokens.
"""

from __future__ import annotations

import numpy as np

__all__ = ["sample_from", "verify_linear", "verify_tree"]


def sample_from(rng: np.random.Generator, probs: np.ndarray) -> int:
    """Draw one index from ``probs``, tolerating unnormalised input."""
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.maximum(probs, 0.0)
    total = probs.sum()
    if not np.isfinite(total) or total <= 0.0:
        # Degenerate distribution; fall back to uniform rather than crash.
        return int(rng.integers(probs.shape[0]))
    return int(rng.choice(probs.shape[0], p=probs / total))


def verify_linear(
    prefix,
    draft_tokens,
    draft_dists,
    target,
    temperature: float = 1.0,
    rng: np.random.Generator | None = None,
    greedy: bool = True,
):
    """Verify a straight-line draft of ``len(draft_tokens)`` tokens.

    ``target.dist`` is called once per position. On real hardware those calls
    are a *single* batched forward pass over the drafted positions -- that is
    the entire source of the speedup. The cost model in
    :mod:`specdec.cost_model` charges one target pass, not ``k`` of them.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    accepted: list[int] = []

    for i, drafted in enumerate(draft_tokens):
        p = target.dist(list(prefix) + accepted, temperature)
        drafted = int(drafted)

        if greedy:
            best = int(np.argmax(p))
            if best == drafted:
                accepted.append(best)
                continue
            return accepted, best, len(accepted), False

        q = np.asarray(draft_dists[i], dtype=np.float64)
        p_x = float(p[drafted])
        q_x = float(q[drafted])

        # Accept with probability min(1, p(x)/q(x)).
        if q_x <= 0.0 or rng.random() < min(1.0, p_x / q_x):
            accepted.append(drafted)
            continue

        # Rejected: resample from the normalised residual max(0, p - q).
        residual = np.maximum(p - q, 0.0)
        total = residual.sum()
        corrected = sample_from(rng, residual) if total > 0.0 else sample_from(rng, p)
        return accepted, corrected, len(accepted), False

    # Whole draft accepted -> the same pass hands back one bonus token.
    p = target.dist(list(prefix) + accepted, temperature)
    bonus = int(np.argmax(p)) if greedy else sample_from(rng, p)
    return accepted, bonus, len(accepted), True


def verify_tree(
    prefix,
    candidates,
    target,
    temperature: float = 1.0,
):
    """Greedy verification of a candidate tree (Medusa-style).

    ``candidates[j]`` is the set of tokens the drafter is willing to accept at
    depth ``j``. With tree attention the target scores every node in one pass,
    so the accepted prefix is simply the longest run in which the target's own
    arg-max appears among that depth's candidates. Widening the tree therefore
    buys coverage -- and costs verification work, which
    :mod:`specdec.cost_model` charges for.

    Greedy only. A distribution-preserving sampling rule over a tree needs
    per-branch normalisation that would obscure the point being demonstrated
    here; use ``verify_linear`` for the sampling path.
    """
    accepted: list[int] = []

    for depth_candidates in candidates:
        p = target.dist(list(prefix) + accepted, temperature)
        best = int(np.argmax(p))
        if best in depth_candidates:
            accepted.append(best)
            continue
        return accepted, best, len(accepted), False

    p = target.dist(list(prefix) + accepted, temperature)
    return accepted, int(np.argmax(p)), len(accepted), True
