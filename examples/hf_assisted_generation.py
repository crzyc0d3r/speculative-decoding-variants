"""Two-model speculative decoding on real weights, via Hugging Face.

Transformers ships speculative decoding as a single extra argument to
``generate()``: ``assistant_model``. Everything in this file other than that
one argument is ordinary generation code -- which is the point. The two-model
approach is the one you can try today without touching the target model.

    pip install -r requirements-optional.txt
    python examples/hf_assisted_generation.py

Defaults to the OPT pair (6.7B target, 125M drafter), which needs a CUDA GPU
with roughly 16 GB free and downloads about 13 GB the first time. For a laptop
run, pass a smaller pair:

    python examples/hf_assisted_generation.py \\
        --target facebook/opt-1.3b --draft facebook/opt-125m --max-new-tokens 60

The output is identical to running the target alone under greedy decoding.
Only the wall clock changes -- and with a streamer attached you can watch
tokens arrive in bursts as each accepted draft block lands, instead of the
even drip of standard decoding.
"""

from __future__ import annotations

import argparse
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="facebook/opt-6.7b")
    parser.add_argument("--draft", default="facebook/opt-125m")
    parser.add_argument(
        "--prompt",
        default="Explain how a transformer model processes input tokens step by step.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable token streaming (cleaner timings, less to watch).",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Only run the speculative pass.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Imported here so that --help works without torch installed.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

    tokenizer = AutoTokenizer.from_pretrained(args.target)

    # The target is the model whose output quality we want. The draft model is
    # the cheap one that proposes candidates. Same family here, so both share a
    # tokenizer and verification happens directly at the token-ID level.
    target = AutoModelForCausalLM.from_pretrained(
        args.target, torch_dtype=torch.float16, device_map="auto"
    )
    draft = AutoModelForCausalLM.from_pretrained(
        args.draft, torch_dtype=torch.float16, device_map="auto"
    )

    streamer = None if args.no_stream else TextStreamer(tokenizer, skip_special_tokens=True)
    inputs = tokenizer(args.prompt, return_tensors="pt").to(target.device)

    # generate() returns prompt + completion. Only the completion was produced
    # one-token-per-pass, so the prompt must come off before quoting tok/s.
    prompt_length = int(inputs["input_ids"].shape[1])

    baseline_seconds = None
    if not args.skip_baseline:
        # Standard decoding: one full forward pass through the target per token.
        print("\n=== standard decoding ===")
        start = time.perf_counter()
        baseline_out = target.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            streamer=streamer,
        )
        baseline_seconds = time.perf_counter() - start
        baseline_new = len(baseline_out[0]) - prompt_length
        print(f"\n  runtime:     {baseline_seconds:.2f}s")
        print(f"  token speed: {baseline_new / baseline_seconds:.1f} tok/s")

    # Speculative decoding. The ONLY change is assistant_model=draft.
    # Behind it: the drafter proposes ~5 tokens autoregressively, the target
    # verifies all of them in one pass, accepted tokens go straight out, and the
    # first rejected token is replaced by the target's own prediction.
    print("\n=== speculative decoding ===")
    start = time.perf_counter()
    spec_out = target.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        assistant_model=draft,
        streamer=streamer,
    )
    spec_seconds = time.perf_counter() - start
    spec_new = len(spec_out[0]) - prompt_length
    print(f"\n  runtime:     {spec_seconds:.2f}s")
    print(f"  token speed: {spec_new / spec_seconds:.1f} tok/s")

    if baseline_seconds is not None:
        print(f"  speedup:     {baseline_seconds / spec_seconds:.2f}x")
        same = spec_out[0].tolist() == baseline_out[0].tolist()
        print(f"  identical output: {same}")
        if not same:
            print(
                "  (a mismatch here means the two runs did not use the same "
                "decoding settings -- greedy speculative decoding is exactly "
                "equivalent to greedy decoding)"
            )


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Notes on the tokenizer constraint
# ---------------------------------------------------------------------------
#
# Verification compares the two models' distributions position by position, so
# historically both models had to share a tokenizer: if one splits a word into
# three tokens and the other into two, the distributions live over different
# spaces and there is nothing meaningful to compare. That restricted the
# technique to same-family pairs.
#
# Universal Assisted Generation (Transformers 4.46, October 2024) lifts it. UAG
# decodes the drafter's tokens back to text, re-encodes them with the target's
# tokenizer, and aligns the two sequences by longest common subsequence. Any
# two models can now be paired -- at a cost: matched-tokenizer pairs report
# roughly 1.5-3x, cross-tokenizer pairs roughly 1.5-1.9x, the gap being the
# re-encoding overhead.
#
# A practical trap: Transformers compares full tokenizer *configs*, including
# chat templates, not just vocabularies. Two Instruct variants from one family
# can share a vocabulary and still be routed down the slower UAG path because
# their chat templates differ. Using the base checkpoints instead keeps you on
# the native path.
