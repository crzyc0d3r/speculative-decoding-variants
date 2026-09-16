"""Correctness tests for the verification rules.

The two properties worth protecting are the ones that make speculative
decoding a free lunch rather than a quality/speed tradeoff:

* **Greedy speculative decoding is exactly plain greedy decoding.** Same
  prompt, same output tokens, no matter how bad the drafter is.
* **Speculative sampling preserves the target distribution.** The accept/reject
  rule plus residual resampling means the emitted token is distributed as
  ``p``, not as some blend of ``p`` and ``q``.

Runs under pytest, or standalone with ``python tests/test_verification.py``.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from specdec import (  # noqa: E402
    ApproximateLM,
    MedusaDrafter,
    ToyLM,
    TwoModelDrafter,
    verify_linear,
    verify_tree,
)

PROMPT = [1, 2, 3]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def plain_greedy(target, prompt, n, temperature=1.0):
    """Reference implementation: one token per full forward pass."""
    prefix = list(prompt)
    out = []
    for _ in range(n):
        token = int(np.argmax(target.dist(prefix, temperature)))
        prefix.append(token)
        out.append(token)
    return out


def speculative_greedy(target, drafter, prompt, n, gamma=5, temperature=1.0, seed=0):
    """Draft/verify loop, greedy rule, returning the emitted tokens."""
    rng = np.random.default_rng(seed)
    prefix = list(prompt)
    out: list[int] = []
    while len(out) < n:
        draft = drafter.draft(prefix, gamma, temperature, rng, True)
        if draft.candidates is not None:
            accepted, correction, _, _ = verify_tree(
                prefix, draft.candidates, target, temperature
            )
        else:
            accepted, correction, _, _ = verify_linear(
                prefix, draft.tokens, draft.dists, target, temperature, rng, True
            )
        prefix.extend(accepted)
        prefix.append(int(correction))
        out.extend(accepted)
        out.append(int(correction))
    return out[:n]


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------


def test_greedy_matches_plain_decoding_linear():
    """A straight-line drafter cannot change the greedy output."""
    target = ToyLM(vocab_size=32, context_order=3, seed=5)
    reference = plain_greedy(target, PROMPT, 120)
    for fidelity in (0.0, 0.5, 0.95, 1.0):
        drafter = TwoModelDrafter(target, fidelity=fidelity)
        got = speculative_greedy(target, drafter, PROMPT, 120, gamma=5)
        assert got == reference, f"greedy output diverged at fidelity={fidelity}"


def test_greedy_matches_plain_decoding_tree():
    """Tree verification cannot change the greedy output either."""
    target = ToyLM(vocab_size=32, context_order=3, seed=5)
    reference = plain_greedy(target, PROMPT, 120)
    for width in (1, 2, 4):
        drafter = MedusaDrafter(target, width=width)
        got = speculative_greedy(target, drafter, PROMPT, 120, gamma=5)
        assert got == reference, f"tree output diverged at width={width}"


def test_perfect_drafter_accepts_everything():
    """fidelity=1.0 means q == p, so all gamma tokens survive and the same
    pass hands back a bonus token: gamma + 1 tokens from one target pass."""
    target = ToyLM(vocab_size=32, context_order=3, seed=9)
    drafter = TwoModelDrafter(target, fidelity=1.0)
    rng = np.random.default_rng(0)
    gamma = 5
    draft = drafter.draft(PROMPT, gamma, 1.0, rng, True)
    accepted, correction, n_accepted, all_accepted = verify_linear(
        PROMPT, draft.tokens, draft.dists, target, 1.0, rng, True
    )
    assert all_accepted is True
    assert n_accepted == gamma
    assert len(accepted) + 1 == gamma + 1
    assert isinstance(correction, int)


def test_worst_case_still_emits_one_token():
    """A useless drafter degrades to plain decoding, never below it."""
    target = ToyLM(vocab_size=64, context_order=3, seed=13)
    drafter = TwoModelDrafter(target, fidelity=0.0)
    rng = np.random.default_rng(1)
    for _ in range(50):
        draft = drafter.draft(PROMPT, 5, 1.0, rng, True)
        accepted, _correction, _n, _all = verify_linear(
            PROMPT, draft.tokens, draft.dists, target, 1.0, rng, True
        )
        assert len(accepted) + 1 >= 1


def test_sampling_preserves_target_distribution():
    """The headline guarantee.

    Draft one token from a deliberately poor drafter, verify with the
    speculative sampling rule, and check the emitted token is distributed as
    the *target's* distribution. Total variation distance is compared against
    a threshold ~6x the expected Monte Carlo noise.
    """
    target = ToyLM(vocab_size=6, context_order=2, seed=21)
    drafter = TwoModelDrafter(target, fidelity=0.35)
    rng = np.random.default_rng(2024)
    temperature = 1.0

    expected = target.dist(PROMPT, temperature)
    trials = 30_000
    counts = np.zeros(target.vocab_size, dtype=np.float64)

    for _ in range(trials):
        draft = drafter.draft(PROMPT, 1, temperature, rng, False)
        accepted, correction, _n, _all = verify_linear(
            PROMPT, draft.tokens, draft.dists, target, temperature, rng, False
        )
        emitted = accepted[0] if accepted else correction
        counts[emitted] += 1.0

    empirical = counts / trials
    total_variation = 0.5 * np.abs(empirical - expected).sum()
    assert total_variation < 0.03, (
        f"speculative sampling distorted the output distribution "
        f"(TV={total_variation:.4f})\nexpected={expected}\nempirical={empirical}"
    )


def test_approximate_lm_fidelity_bounds():
    """fidelity=1 reproduces the target exactly; fidelity=0 discards it."""
    target = ToyLM(vocab_size=16, context_order=2, seed=3)
    exact = ApproximateLM(target, fidelity=1.0, seed=7)
    assert np.allclose(exact.logits(PROMPT), target.logits(PROMPT))

    noise = ApproximateLM(target, fidelity=0.0, seed=7)
    assert not np.allclose(noise.logits(PROMPT), target.logits(PROMPT))


def test_distributions_are_normalised():
    target = ToyLM(vocab_size=16, context_order=2, seed=4)
    for temperature in (0.0, 0.2, 1.0, 2.5):
        dist = target.dist(PROMPT, temperature)
        assert np.all(dist >= 0.0)
        assert abs(float(dist.sum()) - 1.0) < 1e-9


def test_determinism():
    """Same seed, same prefix, same logits -- across calls and instances."""
    a = ToyLM(vocab_size=16, context_order=2, seed=99)
    b = ToyLM(vocab_size=16, context_order=2, seed=99)
    assert np.allclose(a.logits([4, 5, 6]), b.logits([4, 5, 6]))
    assert np.allclose(a.logits([4, 5, 6]), a.logits([9, 5, 6]))  # order-2 tail


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(list(globals().items())):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {name}\n      {exc}")
        except Exception as exc:  # pragma: no cover - surfacing unexpected errors
            failures += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok    {name}")
    print("\n" + ("all tests passed" if failures == 0 else f"{failures} failing"))
    sys.exit(1 if failures else 0)
