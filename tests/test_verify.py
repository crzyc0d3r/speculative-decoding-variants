"""Verification is the correctness boundary, so it gets the most tests."""

import random

import pytest

from variants.core import argmax
from variants.target import TargetModel
from variants.verify import verify_greedy, verify_sampling


def test_a_cycle_always_advances_at_least_one_token():
    target = TargetModel()
    context = [1, 2, 3, 4]
    wrong = [[(argmax(target.distribution(context)) + 1) % target.vocab_size]]
    result = verify_greedy(target, context, wrong)
    assert result.advance == 1
    assert result.matched == 0


def test_full_acceptance_yields_a_bonus_token():
    target = TargetModel()
    context = [5, 6, 7]
    oracle = target.greedy_continuation(context, 4)
    levels = [[token] for token in oracle]
    result = verify_greedy(target, context, levels)
    assert result.matched == 4
    assert result.advance == 5
    assert result.tokens[:4] == oracle


def test_rejection_keeps_the_matching_prefix_and_one_correction():
    target = TargetModel()
    context = [9, 1, 1]
    oracle = target.greedy_continuation(context, 4)
    levels = [[oracle[0]], [oracle[1]], [(oracle[2] + 1) % target.vocab_size], [oracle[3]]]
    result = verify_greedy(target, context, levels)
    assert result.matched == 2
    assert result.advance == 3
    assert result.tokens == oracle[:3]


def test_committed_tokens_are_always_the_targets_own_tokens():
    target = TargetModel()
    rng = random.Random(3)
    for _ in range(50):
        context = [rng.randrange(target.vocab_size) for _ in range(5)]
        levels = [[rng.randrange(target.vocab_size)] for _ in range(4)]
        result = verify_greedy(target, context, levels)
        expected = target.greedy_continuation(context, result.advance)
        assert result.tokens == expected


def test_tree_accepts_when_any_candidate_matches():
    target = TargetModel()
    context = [2, 2, 2]
    oracle = target.greedy_continuation(context, 2)
    decoy = (oracle[0] + 1) % target.vocab_size
    levels = [[decoy, oracle[0]], [oracle[1]]]
    result = verify_greedy(target, context, levels)
    assert result.matched == 2
    assert result.advance == 3


def test_sampling_rejects_a_linear_draft_requirement():
    target = TargetModel()
    with pytest.raises(ValueError):
        verify_sampling(target, [1, 2], [[1, 2]], [[0.5] * target.vocab_size],
                        random.Random(0))


def test_sampling_accepts_everything_when_draft_equals_target():
    target = TargetModel()
    context = [4, 4, 4]
    ctx = list(context)
    levels = []
    dists = []
    for _ in range(4):
        dist = target.distribution(ctx)
        token = argmax(dist)
        levels.append([token])
        dists.append(dist)
        ctx.append(token)
    # p/q == 1 at the drafted token, so every position is accepted.
    result = verify_sampling(target, context, levels, dists, random.Random(11))
    assert result.matched == 4
    assert result.advance == 5


def test_sampling_never_emits_more_than_the_draft_plus_one():
    target = TargetModel()
    rng = random.Random(5)
    uniform = [1.0 / target.vocab_size] * target.vocab_size
    for _ in range(40):
        context = [rng.randrange(target.vocab_size) for _ in range(4)]
        levels = [[rng.randrange(target.vocab_size)] for _ in range(3)]
        result = verify_sampling(target, context, levels, [uniform] * 3, rng)
        assert 1 <= result.advance <= 4
        assert 0.0 <= result.acceptance_rate <= 1.0
