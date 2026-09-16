"""A runnable study of speculative decoding: the two-model baseline, and the
four ways to fold drafting into the target model itself.

Quick start::

    from specdec import ToyLM, build_all, run

    target = ToyLM(vocab_size=64, seed=7)
    for drafter in build_all(target):
        result = run(target, drafter, n_tokens=400, gamma=5)
        print(f"{result.name:18s} {result.tokens_per_cost:.2f}x")

See ``examples/run_comparison.py`` for the full comparison, and
``examples/hf_assisted_generation.py`` for the same idea on real weights.
"""

from .cost_model import DEFAULT_COSTS, CostModel, speedup
from .drafters import (
    DiffusionDrafter,
    Draft,
    Drafter,
    EagleDrafter,
    MedusaDrafter,
    SelfSpeculativeDrafter,
    TwoModelDrafter,
    build_all,
)
from .simulate import Result, run, sweep_gamma
from .toy_lm import ApproximateLM, ToyLM, pseudo_logits, softmax
from .verification import sample_from, verify_linear, verify_tree

__version__ = "1.0.0"

__all__ = [
    "ApproximateLM",
    "CostModel",
    "DEFAULT_COSTS",
    "DiffusionDrafter",
    "Draft",
    "Drafter",
    "EagleDrafter",
    "MedusaDrafter",
    "Result",
    "SelfSpeculativeDrafter",
    "ToyLM",
    "TwoModelDrafter",
    "build_all",
    "pseudo_logits",
    "run",
    "sample_from",
    "softmax",
    "speedup",
    "sweep_gamma",
    "verify_linear",
    "verify_tree",
]
