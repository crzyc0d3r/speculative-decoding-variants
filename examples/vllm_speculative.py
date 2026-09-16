"""Speculative decoding in vLLM, for production serving.

vLLM supports draft models, EAGLE, n-gram and MTP drafting out of the box, so
in a real deployment you configure a variant rather than implement one.

    pip install vllm
    python examples/vllm_speculative.py --help

This script is a configuration reference more than a demo: the model sizes
below need real GPUs. By default it only prints the config that would be used,
without loading anything; pass ``--run`` to actually construct the engine.

IMPORTANT -- the API moved. vLLM's V1 engine replaced the flat
``speculative_model`` / ``num_speculative_tokens`` keyword arguments with a
single ``speculative_config`` dictionary. Both forms are shown; pick the one
matching your installed version, and check ``vllm.__version__`` if unsure.
"""

from __future__ import annotations

import argparse
import json

# --------------------------------------------------------------------------
# Legacy keyword form (vLLM V0 engine, roughly <= 0.8)
# --------------------------------------------------------------------------
#
#     from vllm import LLM, SamplingParams
#
#     llm = LLM(
#         model="Qwen/Qwen2.5-72B-Instruct",
#         speculative_model="Qwen/Qwen2.5-0.5B-Instruct",
#         num_speculative_tokens=5,
#         tensor_parallel_size=4,
#     )
#
#     outputs = llm.generate(
#         ["Explain speculative decoding."],
#         SamplingParams(temperature=0, max_tokens=256),
#     )

LEGACY_KWARGS = {
    "model": "Qwen/Qwen2.5-72B-Instruct",
    "speculative_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "num_speculative_tokens": 5,
    "tensor_parallel_size": 4,
}

# --------------------------------------------------------------------------
# Current form (vLLM V1 engine): one speculative_config dict
# --------------------------------------------------------------------------

CONFIGS = {
    # Variant 1: a separate small model from the same family. No training, no
    # changes to the target. The thing to try first.
    "draft-model": {
        "model": "Qwen/Qwen2.5-72B-Instruct",
        "tensor_parallel_size": 4,
        "speculative_config": {
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "num_speculative_tokens": 5,
        },
    },
    # Variant 2: EAGLE. Drafts from the target's own penultimate hidden state,
    # so there is no second set of weights and no tokenizer to reconcile -- but
    # the head is trained against one specific target checkpoint.
    "eagle": {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "speculative_config": {
            "method": "eagle",
            "model": "yuhuili/EAGLE-LLaMA3.1-Instruct-8B",
            "num_speculative_tokens": 5,
        },
    },
    # No drafting model at all: match literal n-grams from the prompt. Costs
    # nothing to run and works startlingly well when the output quotes the
    # input (summarisation, editing, RAG answers grounded in a passage).
    # Useless when the output is genuinely novel.
    "ngram": {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "speculative_config": {
            "method": "ngram",
            "num_speculative_tokens": 5,
            "prompt_lookup_max": 4,
            "prompt_lookup_min": 2,
        },
    },
    # Multi-token prediction: the drafting heads ship inside the checkpoint,
    # the Medusa idea folded into pretraining.
    "mtp": {
        "model": "deepseek-ai/DeepSeek-V3",
        "speculative_config": {"method": "deepseek_mtp", "num_speculative_tokens": 2},
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(CONFIGS), default="draft-model")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Actually construct the LLM and generate (needs the GPUs).",
    )
    parser.add_argument("--prompt", default="Explain speculative decoding.")
    parser.add_argument("--max-tokens", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CONFIGS[args.variant]

    print(f"variant: {args.variant}")
    print(json.dumps(config, indent=2))

    if not args.run:
        print(
            "\nDry run. Pass --run to load the model and generate.\n"
            "Tune num_speculative_tokens against your own traffic: the optimum "
            "moves with\nacceptance rate and batch size, and heavy batching "
            "shrinks the gain because\nthe GPU is already busy during each "
            "decode step."
        )
        return

    from vllm import LLM, SamplingParams  # imported late so --help stays cheap

    llm = LLM(**config)
    outputs = llm.generate(
        [args.prompt], SamplingParams(temperature=0, max_tokens=args.max_tokens)
    )
    for output in outputs:
        print(output.outputs[0].text)


if __name__ == "__main__":
    main()
