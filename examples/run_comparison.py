"""Compare all five drafting strategies on the same target model.

    python examples/run_comparison.py

Runs entirely on CPU with no downloads. Four sections:

1. Head-to-head at a fixed draft length.
2. A ``gamma`` sweep, showing that variants whose drafting cost scales with the
   draft length have an interior optimum -- and that the two flat-cost variants
   do not.
3. The drafter-size inversion: a bigger drafter accepts more and can still be
   slower overall.
4. Temperature and the acceptance rate under speculative *sampling*, reported
   next to the analytic distribution overlap it should equal.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from specdec import (  # noqa: E402
    ToyLM,
    TwoModelDrafter,
    build_all,
    run,
    sweep_gamma,
)

TARGET = ToyLM(vocab_size=64, context_order=3, seed=7)
N_TOKENS = 600
PROMPT = (1, 2, 3)


def rule(title: str, width: int = 84) -> None:
    print("\n" + title)
    print("-" * width)


def section_head_to_head(gamma: int = 5) -> None:
    rule(f"1. Head to head  (gamma={gamma}, greedy, {N_TOKENS} tokens)")
    print(
        f"{'variant':<18}{'accept':>8}{'tok/pass':>10}{'draft $':>9}"
        f"{'verify $':>10}{'draft %':>9}{'tok/cost':>10}"
    )
    for drafter in build_all(TARGET):
        r = run(
            TARGET, drafter, n_tokens=N_TOKENS, gamma=gamma, greedy=True, prompt=PROMPT
        )
        print(
            f"{r.name:<18}{r.acceptance_rate:>8.1%}{r.tokens_per_pass:>10.2f}"
            f"{r.draft_cost:>9.1f}{r.verify_cost:>10.1f}"
            f"{r.draft_cost_share:>9.1%}{r.tokens_per_cost:>10.2f}x"
        )
    print(
        "\ntok/pass ignores drafting cost. tok/cost is the number that decides\n"
        "deployment: tokens per unit of total work, where plain decoding = 1.00x."
    )


def section_gamma_sweep(gammas=(1, 2, 3, 4, 5, 6, 8, 10, 12, 16)) -> None:
    rule("2. Draft length sweep  (tok/cost by gamma)")
    header = f"{'variant':<18}" + "".join(f"{g:>7}" for g in gammas) + f"{'best':>8}"
    print(header)
    for drafter in build_all(TARGET):
        results = sweep_gamma(
            TARGET,
            drafter,
            gammas=gammas,
            n_tokens=N_TOKENS,
            greedy=True,
            prompt=PROMPT,
        )
        scores = [r.tokens_per_cost for r in results]
        best = gammas[int(np.argmax(scores))]
        row = "".join(f"{s:>7.2f}" for s in scores)
        print(f"{drafter.name:<18}{row}{best:>8}")
    print(
        "\nTwo-model, EAGLE and self-speculative pay per drafted token, so pushing\n"
        "gamma eventually costs more than it returns. Medusa and diffusion pay a\n"
        "flat drafting cost, so only acceptance decay limits them."
    )


def section_drafter_size(gamma: int = 5) -> None:
    rule("3. Drafter size: higher acceptance, higher drafting latency")
    print(f"{'drafter size':<18}{'fidelity':>10}{'accept':>9}{'tok/pass':>10}{'tok/cost':>10}")
    # (label, fidelity, per-token drafting cost as a fraction of a target pass)
    sizes = [
        ("~1% of target", 0.60, 0.010),
        ("~3% of target", 0.74, 0.030),
        ("~8% of target", 0.84, 0.080),
        ("~15% of target", 0.90, 0.150),
    ]
    for label, fidelity, cost in sizes:
        drafter = TwoModelDrafter(TARGET, fidelity=fidelity, per_token_cost=cost)
        r = run(
            TARGET, drafter, n_tokens=N_TOKENS, gamma=gamma, greedy=True, prompt=PROMPT
        )
        print(
            f"{label:<18}{fidelity:>10.2f}{r.acceptance_rate:>9.1%}"
            f"{r.tokens_per_pass:>10.2f}{r.tokens_per_cost:>10.2f}x"
        )
    print(
        "\nAcceptance climbs monotonically with drafter size. Throughput does not:\n"
        "past some point the drafter's own latency eats the tokens it wins."
    )


def analytic_overlap(target, drafter, prefix, temperature: float) -> float:
    """sum_x min(p(x), q(x)) -- the exact probability that speculative sampling
    accepts a drafted token, and equal to ``1 - TV(p, q)``."""
    p = target.dist(prefix, temperature)
    q = drafter.lm.dist(prefix, temperature)
    return float(np.minimum(p, q).sum())


def section_temperature(gamma: int = 5) -> None:
    rule("4. Temperature under speculative sampling")
    print(
        f"{'temperature':<13}{'accept @g=1':>13}{'overlap':>10}"
        f"{'accept @g=' + str(gamma):>13}{'tok/cost':>11}"
    )
    drafter = TwoModelDrafter(TARGET, fidelity=0.74)
    for temperature in (0.2, 0.5, 0.7, 1.0, 1.5, 2.0):
        # gamma=1 isolates the per-token acceptance probability, which is the
        # quantity the analytic overlap predicts.
        single = run(
            TARGET,
            drafter,
            n_tokens=N_TOKENS,
            gamma=1,
            temperature=temperature,
            greedy=False,
            prompt=PROMPT,
        )
        block = run(
            TARGET,
            drafter,
            n_tokens=N_TOKENS,
            gamma=gamma,
            temperature=temperature,
            greedy=False,
            prompt=PROMPT,
        )
        overlap = analytic_overlap(TARGET, drafter, list(PROMPT), temperature)
        print(
            f"{temperature:<13.1f}{single.acceptance_rate:>13.1%}{overlap:>10.3f}"
            f"{block.acceptance_rate:>13.1%}{block.tokens_per_cost:>10.2f}x"
        )
    print(
        "\nUnder the sampling rule a drafted token survives with probability\n"
        "min(1, p(x)/q(x)), so the per-token acceptance probability is exactly\n"
        "the overlap sum_x min(p, q) = 1 - TV(p, q). The 'accept @g=1' column\n"
        "measures that directly and should track the analytic overlap; residual\n"
        "gap is Monte Carlo noise plus the fact that the analytic figure is\n"
        "computed at one fixed context while the run walks many.\n\n"
        "'accept @g=" + str(gamma) + "' is lower by construction, and that is not a\n"
        "discrepancy: verification stops at the first rejection, so with a\n"
        "per-token rate a the expected accepted count over gamma proposals is\n"
        "sum(a^k for k=1..gamma), which divided by gamma is always below a.\n"
        "Longer drafts always show a worse headline acceptance rate.\n\n"
        "Greedy decoding is temperature-invariant by construction -- arg-max does\n"
        "not move -- so this effect exists only on the sampling path."
    )


def main() -> None:
    print("Speculative decoding: five drafting strategies, one verifier")
    print(f"target vocab={TARGET.vocab_size}  context_order={TARGET.context_order}")
    section_head_to_head()
    section_gamma_sweep()
    section_drafter_size()
    section_temperature()
    print(
        "\nAll figures come from the relative cost model in specdec/cost_model.py.\n"
        "They are modelling choices, not measurements from a serving stack --\n"
        "retune the constants to your own hardware before trusting a ranking."
    )


if __name__ == "__main__":
    main()
