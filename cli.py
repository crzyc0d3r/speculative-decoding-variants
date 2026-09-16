"""Command line entry point.

    python cli.py compare                 # all four variants side by side
    python cli.py sweep --knob length     # how the ranking moves with draft length
    python cli.py equivalence             # show that the output is unchanged
"""

from __future__ import annotations

import argparse
from typing import List

from variants.benchmark import decode_speculative, evaluate, format_table, random_context
from variants.cost import CostModel
from variants.drafters import FeatureDrafter, MultiHeadDrafter, default_drafters
from variants.target import TargetModel
import random


def build_target(args: argparse.Namespace) -> TargetModel:
    return TargetModel(vocab_size=args.vocab, temperature=args.temperature,
                       determinism=args.determinism)


def build_cost_model(args: argparse.Namespace) -> CostModel:
    return CostModel(batch_pressure=args.batch_pressure)


def cmd_compare(args: argparse.Namespace) -> None:
    target = build_target(args)
    model = build_cost_model(args)
    summaries = [
        evaluate(target, drafter, k=args.length, cycles=args.cycles, seed=args.seed,
                 cost_model=model)
        for drafter in default_drafters()
    ]
    print(f"determinism={args.determinism}  draft length={args.length}  "
          f"cycles={args.cycles}  batch pressure={args.batch_pressure}")
    print()
    print(format_table(summaries, model))
    print()
    for summary in summaries:
        print(f"{summary.name:16s} {summary.blurb}")
        print(f"{'':16s} memory: {summary.memory_note}")


def cmd_sweep(args: argparse.Namespace) -> None:
    model = build_cost_model(args)
    if args.knob == "length":
        values: List[float] = [1, 2, 3, 4, 5, 6, 8]
        label = "draft length"
    else:
        values = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        label = "determinism"
    drafters = default_drafters()
    header = f"{label:>13s} | " + " | ".join(f"{d.name:>16s}" for d in drafters)
    print(header)
    print("-" * len(header))
    for value in values:
        if args.knob == "length":
            target = build_target(args)
            k = int(value)
        else:
            target = TargetModel(vocab_size=args.vocab, temperature=args.temperature,
                                 determinism=float(value))
            k = args.length
        cells = []
        for drafter in drafters:
            summary = evaluate(target, drafter, k=k, cycles=args.cycles, seed=args.seed,
                               cost_model=model)
            cells.append(f"{summary.speedup(model):>15.2f}x")
        print(f"{value:>13} | " + " | ".join(cells))


def cmd_equivalence(args: argparse.Namespace) -> None:
    """Accelerated greedy decoding must reproduce plain greedy decoding exactly."""
    target = build_target(args)
    rng = random.Random(args.seed)
    context = random_context(rng, target.vocab_size)
    reference = target.greedy_continuation(context, args.tokens)
    print(f"plain greedy decode: {reference}")
    ok = True
    for drafter in default_drafters():
        produced = decode_speculative(target, context, args.tokens, drafter, k=args.length)
        same = produced == reference
        ok = ok and same
        print(f"{drafter.name:16s} {'identical' if same else 'DIFFERENT'} {produced}")
    print()
    print("every variant reproduced the target's own output" if ok
          else "a variant diverged, which means verification is broken")


def cmd_ambiguity(args: argparse.Namespace) -> None:
    """Feature drafting with and without the shifted token sequence."""
    target = build_target(args)
    model = build_cost_model(args)
    for use_shifted in (True, False):
        drafter = FeatureDrafter(use_shifted_tokens=use_shifted)
        summary = evaluate(target, drafter, k=args.length, cycles=args.cycles,
                           seed=args.seed, cost_model=model)
        state = "with shifted tokens" if use_shifted else "without shifted tokens"
        print(f"{state:24s} acceptance {summary.acceptance_rate * 100:5.1f}%  "
              f"{summary.speedup(model):.2f}x")


def cmd_tree_width(args: argparse.Namespace) -> None:
    """Wider candidate trees buy coverage with verification work."""
    target = build_target(args)
    model = build_cost_model(args)
    for width in (1, 2, 3, 4):
        drafter = MultiHeadDrafter(widths=tuple([1] + [width] * (args.length - 1)))
        summary = evaluate(target, drafter, k=args.length, cycles=args.cycles,
                           seed=args.seed, cost_model=model)
        print(f"width {width}  nodes {summary.nodes:5.1f}  "
              f"acceptance {summary.acceptance_rate * 100:5.1f}%  "
              f"verify {summary.mean_verify_cost:.2f}  "
              f"{summary.speedup(model):.2f}x")


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vocab", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="softmax temperature, which matters under sampling verification")
    parser.add_argument("--determinism", type=float, default=0.5,
                        help="how far the visible context settles the next token on its own; "
                             "high is code-like, low is open-ended writing")
    parser.add_argument("--length", type=int, default=4, help="tokens proposed per cycle")
    parser.add_argument("--cycles", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-pressure", type=float, default=0.0,
                        help="0 for an idle GPU, 1 for one already saturated by other requests")
    parser.add_argument("--tokens", type=int, default=24, help="tokens to emit in equivalence mode")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("compare", help="all four variants side by side")
    sweep = sub.add_parser("sweep", help="move one knob and watch the ranking")
    sweep.add_argument("--knob", choices=("length", "determinism"), default="length")
    sub.add_parser("equivalence", help="accelerated output equals plain greedy output")
    sub.add_parser("ambiguity", help="feature drafting with and without shifted tokens")
    sub.add_parser("tree-width", help="candidate tree width against verification cost")

    args = parser.parse_args(argv)
    commands = {
        None: cmd_compare,
        "compare": cmd_compare,
        "sweep": cmd_sweep,
        "equivalence": cmd_equivalence,
        "ambiguity": cmd_ambiguity,
        "tree-width": cmd_tree_width,
    }
    commands[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
