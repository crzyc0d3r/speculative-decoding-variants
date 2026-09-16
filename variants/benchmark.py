"""Running the four variants under one identical workload.

The benchmark should reproduce the real workload, because the same drafter looks
very different under different traffic. Low-temperature, code-like generation
produces far more agreement than high-temperature writing, which is why
``temperature`` is the first knob exposed here. Heavy batching also shrinks the
gain, since the GPU is already doing useful work during each decode step; that
effect is modelled by ``batch_pressure``, which raises the effective cost of the
verification pass relative to the tokens it returns.
"""

from __future__ import annotations

import random
from typing import List, Sequence

from .cost import CostModel, VariantSummary
from .drafters import Drafter
from .target import TargetModel
from .verify import VerificationResult, verify_greedy, verify_sampling


def random_context(rng: random.Random, vocab_size: int, length: int = 6) -> List[int]:
    return [rng.randrange(vocab_size) for _ in range(length)]


def run_cycle(target: TargetModel, drafter: Drafter, context: Sequence[int], k: int,
              rng: random.Random, sampling: bool = False) -> tuple:
    """One draft-and-verify cycle. Returns ``(draft, result)``."""
    oracle = target.greedy_continuation(context, k)
    draft = drafter.draft(target, context, k, oracle)
    if sampling:
        if draft.dists is None or draft.is_tree:
            raise ValueError(f"{drafter.name} produces a candidate tree; use greedy verification")
        result = verify_sampling(target, context, draft.levels, draft.dists, rng)
    else:
        result = verify_greedy(target, context, draft.levels)
    return draft, result


def evaluate(target: TargetModel, drafter: Drafter, k: int = 4, cycles: int = 400,
             seed: int = 7, sampling: bool = False,
             cost_model: CostModel = None) -> VariantSummary:
    """Average one variant over many independent cycles."""
    model = cost_model or CostModel()
    rng = random.Random(seed)
    matched = 0
    drafted = 0
    advance = 0
    draft_cost = 0.0
    verify_cost = 0.0
    nodes = 0
    for _ in range(cycles):
        context = random_context(rng, target.vocab_size)
        draft, result = run_cycle(target, drafter, context, k, rng, sampling=sampling)
        matched += result.matched
        drafted += result.drafted
        advance += result.advance
        draft_cost += draft.cost
        verify_cost += model.verification_cost(draft.nodes, len(draft.levels))
        nodes += draft.nodes
    n = float(cycles)
    return VariantSummary(
        name=drafter.name,
        blurb=drafter.blurb,
        draft_length=k,
        acceptance_rate=(matched / drafted) if drafted else 0.0,
        mean_advance=advance / n,
        mean_draft_cost=draft_cost / n,
        mean_verify_cost=verify_cost / n,
        nodes=nodes / n,
        memory_note=drafter.memory_note(),
    )


def decode_speculative(target: TargetModel, context: Sequence[int], n_tokens: int,
                       drafter: Drafter, k: int = 4) -> List[int]:
    """Greedy speculative decoding, run until ``n_tokens`` have been emitted."""
    ctx = list(context)
    out: List[int] = []
    while len(out) < n_tokens:
        oracle = target.greedy_continuation(ctx, k)
        draft = drafter.draft(target, ctx, k, oracle)
        result: VerificationResult = verify_greedy(target, ctx, draft.levels)
        for token in result.tokens:
            if len(out) >= n_tokens:
                break
            out.append(token)
            ctx.append(token)
    return out


def format_table(summaries: Sequence[VariantSummary], model: CostModel = None) -> str:
    """A plain-text comparison table, widest column first."""
    model = model or CostModel()
    header = ["variant", "accept", "tokens/cycle", "draft", "verify", "tokens/pass"]
    rows = [header]
    for s in summaries:
        rows.append([
            s.name,
            f"{s.acceptance_rate * 100:.0f}%",
            f"{s.mean_advance:.2f}",
            f"{s.mean_draft_cost:.2f}",
            f"{s.mean_verify_cost:.2f}",
            f"{s.speedup(model):.2f}x",
        ])
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = []
    for index, row in enumerate(rows):
        lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
        if index == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)
