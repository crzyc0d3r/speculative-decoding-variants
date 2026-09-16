"""Structural properties of the four drafters and the cost model."""

import random

import pytest

from variants.benchmark import decode_speculative, evaluate, format_table
from variants.core import normalize, softmax, top_k
from variants.cost import CostModel
from variants.drafters import (
    EarlyExitDrafter,
    FeatureDrafter,
    MultiHeadDrafter,
    TwoModelDrafter,
    default_drafters,
)
from variants.target import TargetModel


def test_softmax_is_a_distribution():
    dist = softmax([1.0, 2.0, 3.0], temperature=0.5)
    assert pytest.approx(sum(dist), abs=1e-9) == 1.0
    assert all(p > 0 for p in dist)
    assert dist[2] > dist[1] > dist[0]


def test_softmax_rejects_zero_temperature():
    with pytest.raises(ValueError):
        softmax([1.0, 2.0], temperature=0.0)


def test_normalize_falls_back_to_uniform():
    assert normalize([0.0, 0.0, 0.0]) == [pytest.approx(1 / 3)] * 3


def test_top_k_is_ordered_and_clamped():
    values = [0.1, 0.9, 0.5]
    assert top_k(values, 2) == [1, 2]
    assert len(top_k(values, 99)) == 3
    assert len(top_k(values, 0)) == 1


def test_target_distribution_sums_to_one_and_is_deterministic():
    target = TargetModel()
    first = target.distribution([1, 2, 3])
    second = target.distribution([1, 2, 3])
    assert first == second
    assert pytest.approx(sum(first), abs=1e-9) == 1.0


def test_deeper_early_exit_approaches_the_full_distribution():
    target = TargetModel()
    rng = random.Random(2)
    contexts = [[rng.randrange(target.vocab_size) for _ in range(4)] for _ in range(25)]

    def mean_distance(fraction):
        total = 0.0
        for context in contexts:
            full = target.distribution(context)
            early = target.early_distribution(context, fraction)
            total += sum(abs(a - b) for a, b in zip(full, early))
        return total / len(contexts)

    assert mean_distance(0.9) < mean_distance(0.1)
    assert mean_distance(1.0) == pytest.approx(0.0, abs=1e-9)


def test_every_drafter_proposes_the_requested_number_of_positions():
    target = TargetModel()
    context = [1, 1, 2, 3]
    oracle = target.greedy_continuation(context, 5)
    for drafter in default_drafters():
        draft = drafter.draft(target, context, 5, oracle)
        assert draft.length == 5
        assert draft.nodes >= 5
        assert draft.cost >= 0.0


def test_only_the_multi_head_drafter_builds_a_tree():
    target = TargetModel()
    context = [7, 7, 7]
    oracle = target.greedy_continuation(context, 4)
    trees = {d.name: d.draft(target, context, 4, oracle).is_tree for d in default_drafters()}
    assert trees["multi-head-tree"] is True
    assert trees["two-model"] is False
    assert trees["feature-drafting"] is False
    assert trees["early-exit"] is False


def test_linear_drafters_expose_distributions_for_sampling():
    target = TargetModel()
    context = [2, 4, 6]
    oracle = target.greedy_continuation(context, 3)
    for drafter in (TwoModelDrafter(), FeatureDrafter(), EarlyExitDrafter()):
        draft = drafter.draft(target, context, 3, oracle)
        assert draft.dists is not None
        assert len(draft.dists) == 3
        for dist in draft.dists:
            assert pytest.approx(sum(dist), abs=1e-9) == 1.0


def test_shifted_tokens_improve_feature_drafting():
    target = TargetModel()
    with_shift = evaluate(target, FeatureDrafter(use_shifted_tokens=True), cycles=250)
    without = evaluate(target, FeatureDrafter(use_shifted_tokens=False), cycles=250)
    assert with_shift.acceptance_rate > without.acceptance_rate


def test_wider_trees_cost_more_to_verify():
    target = TargetModel()
    narrow = evaluate(target, MultiHeadDrafter(widths=(1, 1, 1, 1)), cycles=80)
    wide = evaluate(target, MultiHeadDrafter(widths=(1, 3, 3, 3)), cycles=80)
    assert wide.nodes > narrow.nodes
    assert wide.mean_verify_cost > narrow.mean_verify_cost
    assert wide.acceptance_rate >= narrow.acceptance_rate


def test_self_drafting_carries_no_extra_weights():
    assert "no extra weights" in EarlyExitDrafter().memory_note()
    assert "second set of weights" in TwoModelDrafter().memory_note()


def test_drafting_cost_grows_with_draft_length_for_sequential_drafters():
    target = TargetModel()
    context = [1, 2, 3]
    for drafter in (TwoModelDrafter(), FeatureDrafter(), EarlyExitDrafter()):
        short = drafter.draft(target, context, 2, target.greedy_continuation(context, 2))
        long = drafter.draft(target, context, 6, target.greedy_continuation(context, 6))
        assert long.cost > short.cost


def test_parallel_heads_draft_in_one_pass():
    target = TargetModel()
    context = [1, 2, 3]
    drafter = MultiHeadDrafter()
    short = drafter.draft(target, context, 2, target.greedy_continuation(context, 2))
    long = drafter.draft(target, context, 6, target.greedy_continuation(context, 6))
    assert long.cost == short.cost


def test_cost_model_charges_for_extra_candidates():
    model = CostModel(node_overhead=0.05)
    assert model.verification_cost(1) == pytest.approx(1.0)
    assert model.verification_cost(5) == pytest.approx(1.2)


def test_batch_pressure_erodes_the_gain():
    idle = CostModel(batch_pressure=0.0)
    busy = CostModel(batch_pressure=1.0)
    assert idle.speedup(3.0, 1.5) == pytest.approx(2.0)
    assert busy.speedup(3.0, 1.5) == pytest.approx(1.0)


def test_acceleration_does_not_change_the_output():
    target = TargetModel()
    rng = random.Random(21)
    for _ in range(5):
        context = [rng.randrange(target.vocab_size) for _ in range(4)]
        reference = target.greedy_continuation(context, 20)
        for drafter in default_drafters():
            assert decode_speculative(target, context, 20, drafter, k=4) == reference


def test_context_determined_workloads_are_easier_to_draft_for():
    easy = evaluate(TargetModel(determinism=0.95), FeatureDrafter(), cycles=200)
    hard = evaluate(TargetModel(determinism=0.05), FeatureDrafter(), cycles=200)
    assert easy.acceptance_rate > hard.acceptance_rate


def test_softmax_temperature_cannot_change_greedy_acceptance():
    # Temperature rescales logits, and rescaling never moves an argmax. This is
    # why the workload knob that matters for greedy verification is determinism.
    cold = evaluate(TargetModel(temperature=0.2), FeatureDrafter(), cycles=60)
    warm = evaluate(TargetModel(temperature=1.4), FeatureDrafter(), cycles=60)
    assert cold.acceptance_rate == pytest.approx(warm.acceptance_rate)


def test_table_renders_every_variant():
    target = TargetModel()
    summaries = [evaluate(target, d, cycles=40) for d in default_drafters()]
    table = format_table(summaries)
    for summary in summaries:
        assert summary.name in table
    assert "tokens/pass" in table
