# Speculative Decoding Variants

A runnable study of speculative decoding: the two-model baseline, plus the four
ways to fold drafting into the target model itself — with a cost model that
says which one actually wins.

## Why this exists

A 70B model in FP16 is about 140 GB of weights. Autoregressive decoding reads
all of them to produce **one token**. On an H100 (3.35 TB/s) that is roughly
42 ms of pure memory traffic per token, and the token it buys is frequently
"the", "is", or "of" — something a 0.5B model would have gotten right.

Speculative decoding exploits that. A cheap drafter proposes several tokens,
the target model checks them **all in one forward pass** — which is
compute-bound like prefill, rather than memory-bound like decode — and keeps
the longest correct prefix. Typical acceptance runs 60–80%, giving 2–3x more
tokens per second.

The part that makes it deployable rather than a quality tradeoff: **the output
is mathematically identical to running the target alone.** The target doesn't
eyeball the draft, it compares full probability distributions and substitutes
its own token wherever it disagrees. Every emitted token is one the target
either approved or produced. A bad drafter costs you throughput, never
quality. `tests/test_verification.py` verifies both halves of that claim
empirically.

What's hard to develop intuition for is the *economics*. Acceptance rate alone
tells you nothing — a bigger drafter accepts more tokens and can still be
slower end to end. This project makes that measurable: it implements the real
accept/reject algorithm against synthetic distributions so the whole thing runs
on a CPU in seconds, and puts a relative cost model around it so the five
strategies can be compared on the only metric that survives contact with a
serving stack: **tokens emitted per unit of total work**.

## The loop

Every variant shares one structure. Only the `draft` box differs.

```mermaid
flowchart TD
    A[Prefix so far] --> B{Drafter}
    B -->|proposes gamma tokens| C[Draft tokens + distributions q]
    C --> D[Target model:<br/>ONE batched forward pass<br/>scores every drafted position]
    D --> E{Compare q against p<br/>position by position}
    E -->|all gamma accepted| F[Emit gamma tokens<br/>+ 1 free bonus token]
    E -->|first mismatch at k| G[Emit k accepted tokens<br/>+ target's correction<br/>discard the rest]
    F --> H[Extend KV cache<br/>with accepted tokens]
    G --> H
    H --> A

    style D fill:#2d3748,color:#fff
    style F fill:#22543d,color:#fff
    style G fill:#742a2a,color:#fff
```

Best case with `gamma=5`: all five accepted plus a bonus token the same pass
already computed — **six tokens from one target pass**. Worst case: everything
rejected, one token emitted, which is exactly plain decoding plus the drafting
overhead. The rejection path is the reason the whole scheme is safe.

KV caching is load-bearing throughout. Speculative decoding reduces *how many*
target passes you need; the KV cache keeps each pass from recomputing accepted
context. They compose — they are not alternatives.

## The five strategies

```mermaid
flowchart LR
    R[Where does the draft<br/>come from?] --> S[Separate model]
    R --> T[Inside the target]

    S --> S1["<b>Two-model</b><br/>small LM, autoregressive<br/>cost: k x drafter pass"]

    T --> T1["<b>EAGLE</b><br/>head on penultimate<br/>hidden state<br/>cost: k x head pass"]
    T --> T2["<b>Medusa</b><br/>parallel heads + tree<br/>cost: 1 sweep, flat in k"]
    T --> T3["<b>Self-speculative</b><br/>target's own first N layers<br/>cost: k x exit_fraction"]
    T --> T4["<b>Diffusion</b><br/>block refined in parallel<br/>cost: steps, flat in k"]

    style S1 fill:#2c5282,color:#fff
    style T1 fill:#2c5282,color:#fff
    style T2 fill:#553c9a,color:#fff
    style T3 fill:#2c5282,color:#fff
    style T4 fill:#553c9a,color:#fff
```

Purple = drafting cost is **flat in the draft length**. That single property
changes where the optimal `gamma` sits, and `examples/run_comparison.py`
sweeps it to show the two curve shapes side by side.

**Two-model.** A small model from the same family drafts; the target verifies.
The target is untouched and most inference stacks already expose it, so this is
the first thing to try. You pay for a second set of weights, a second KV cache,
and a tokenizer that has to line up.

**EAGLE.** Instead of training a whole second model to imitate the target,
train a light head that predicts the target's *second-to-top-layer feature* for
the next position, then push that through the target's existing LM head.
Because different tokens can produce similar hidden states, the head is also
fed the token sequence shifted forward one position to disambiguate. Grounded
in the target's own representations, so acceptance is higher than a standalone
drafter of similar cost — and there is no tokenizer to reconcile. The cost is
coupling: the head is trained per target checkpoint.

**Medusa.** Attach several small heads, head *j* predicting *j* positions
ahead, all firing from the same hidden state in one pass. Drafting becomes flat
in `k`. But head 3 cannot see what head 2 chose, so the guesses don't always
compose — accuracy decays with depth. Medusa recovers with a **candidate
tree**: each head offers its top-*w* tokens and tree attention scores every
branch in one pass. Tree width is the main serving control, trading coverage
against verification work.

**Self-speculative (LayerSkip-style).** The target drafts for itself by exiting
early — run the first *N* layers to draft, the full stack to verify. Nothing
extra to download, train, or cache; drafter and verifier share weights,
vocabulary and activations. But a draft token now costs a real fraction of a
target pass rather than a tiny head, which is why the reported speedups are the
most modest of the five. It also needs the right checkpoint: arbitrary
pretrained models do not have usable early exits, and training for them (layer
dropout, early-exit loss) is a decision made before deployment.

**Diffusion drafting.** Every strategy above still drafts *autoregressively* —
cheaper per token, but one after another. A diffusion head starts from a block
of noise and refines all positions together in a fixed number of steps, so
proposing 16 tokens costs the same as proposing 4. Drafting cost stops scaling
with `k` entirely. Verification is unchanged.

## Two implementations

This repository contains **two independent implementations of the same ideas**,
written against the same source material and kept side by side deliberately.
They share no code.

| | `specdec/` | `variants/` |
|---|---|---|
| Dependencies | numpy | none — pure standard library |
| Strategies | 5 (two-model + four ways to remove it) | 4 |
| Entry point | `examples/run_comparison.py` | `cli.py` |
| Sampling rule | yes, with a Monte Carlo test for distribution preservation | yes |
| Candidate trees | width-per-depth, sparse | branching factor per depth, full node count |
| Extra idea | temperature sweep vs. analytic distribution overlap | `batch_pressure` — models how a busy GPU erodes the gain |

They agree on the parts that matter — the accept/reject rule, the bonus token,
the relative cost accounting — and diverge in style and emphasis. Reading one
against the other is a decent way to work out which details are essential to
speculative decoding and which are incidental to a particular implementation.

Both define a class called `TwoModelDrafter`. They live in separate packages, so
this is only a naming coincidence, not a conflict: import
`specdec.TwoModelDrafter` or `variants.TwoModelDrafter` explicitly.

If you only want one, take `specdec/` for the numpy API and the
distribution-preservation test, or `variants/` for a zero-dependency CLI.

## Code map

```
speculative-decoding-variants/
├── specdec/                       implementation A — numpy library
│   ├── toy_lm.py                  synthetic target + drafter distributions
│   ├── verification.py            the accept/reject rules  <- the core
│   ├── drafters.py                the five drafting strategies
│   ├── cost_model.py              relative latency constants
│   └── simulate.py                the loop + the metrics
├── variants/                      implementation B — stdlib only
│   ├── core.py                    argmax / normalize / sample helpers
│   ├── target.py                  the target model + its prediction heads
│   ├── drafters.py                the four drafting strategies
│   ├── verify.py                  greedy and sampling verification
│   ├── cost.py                    cost model, incl. batch pressure
│   └── benchmark.py               averaging harness + table formatting
├── cli.py                         CLI for implementation B          [CPU]
├── examples/
│   ├── run_comparison.py          implementation A, head to head    [CPU]
│   ├── hf_assisted_generation.py  two-model on real weights         [GPU]
│   └── vllm_speculative.py        production serving configs        [GPU]
└── tests/
    ├── test_verification.py       implementation A guarantees       [CPU]
    ├── test_verify.py             implementation B verification     [CPU]
    └── test_variants.py           implementation B end to end       [CPU]
```

| File | Responsibility |
|---|---|
| `specdec/toy_lm.py` | Turns "a language model" into what the algorithm actually consumes: prefix → distribution. `ToyLM` is a deterministic pseudo-random target; `ApproximateLM` is a drafter's degraded view of it, controlled by one `fidelity` knob (1.0 = identical, 0.0 = noise). Lets the whole study run on CPU with no weights. |
| `specdec/verification.py` | The half that never changes. `verify_linear` implements both the greedy rule and distribution-preserving speculative sampling (accept with `min(1, p/q)`, resample from `max(0, p-q)` on rejection). `verify_tree` implements Medusa-style tree verification. Both always emit one extra token — the correction, or the free bonus. |
| `specdec/drafters.py` | The half that does change. Each variant is a `fidelity` curve plus a `cost` curve: autoregressive drafters keep quality flat and pay per token; Medusa and diffusion pay once but decay with depth. Returns a `Draft` carrying tokens, distributions, cost, and node count. |
| `specdec/cost_model.py` | Every latency in one place, denominated in *one target forward pass = 1.0*. Includes the marginal cost of each extra candidate-tree node. Retune these for your hardware — the rankings depend on them. |
| `specdec/simulate.py` | Runs draft → verify → extend until *n* tokens exist, and reports acceptance rate, tokens per target pass, drafting cost share, and `tokens_per_cost` (baseline decoding = 1.00x). `sweep_gamma` traces the draft-length curve. |
| `examples/run_comparison.py` | Four tables: head-to-head, the `gamma` sweep, the drafter-size inversion, and temperature under sampling. Runs in seconds on a laptop. |
| `examples/hf_assisted_generation.py` | The real thing on real weights. Speculative decoding in Transformers is one argument — `assistant_model` — and this times it against the baseline and asserts the outputs match. Also documents the tokenizer constraint and Universal Assisted Generation. |
| `examples/vllm_speculative.py` | Serving configs for draft-model, EAGLE, n-gram and MTP drafting. Covers both the legacy keyword form and the current `speculative_config` dict, because the API moved between engine versions. |
| `tests/test_verification.py` | Proves greedy speculative decoding is byte-identical to plain greedy decoding at every fidelity from 0.0 to 1.0, and Monte-Carlos the sampling path against the target distribution. Runs under pytest or standalone. |
| `variants/core.py` | The numeric primitives implementation B needs without numpy: `argmax`, `normalize`, and inverse-CDF `sample`. |
| `variants/target.py` | The target model, plus the prediction heads the multi-head drafter reads from. Deterministic, hash-derived, `random.Random` based. |
| `variants/drafters.py` | Four drafters — two-model, feature (EAGLE-style), multi-head (Medusa-style) and early-exit — each returning a `Draft` of candidate *levels*. Every drafter also reports a `memory_note()`, which is the question that usually decides the choice in production. |
| `variants/verify.py` | `verify_greedy` handles both linear drafts and candidate trees (a level passes if *any* candidate matches); `verify_sampling` implements the distribution-preserving rule. |
| `variants/cost.py` | Same relative-cost idea as `specdec/cost_model.py`, plus `batch_pressure`: a 0–1 knob that attenuates the gain to reflect a GPU already saturated by other requests. |
| `variants/benchmark.py` | Averages a variant over many independent cycles and formats the comparison table. |
| `cli.py` | `compare`, `sweep` and `equivalence` subcommands over implementation B. |

## Running it

Implementation B needs nothing at all — no install step:

```bash
python cli.py compare                    # all four variants side by side
python cli.py sweep --knob length        # how the ranking moves with draft length
python cli.py equivalence                # show the output is unchanged
```

Implementation A needs numpy:

```bash
pip install -r requirements.txt

python examples/run_comparison.py        # the study — CPU, seconds
python tests/test_verification.py        # correctness — CPU, ~10s
```

`tests/test_verification.py` runs standalone on numpy alone. The other two test
files use pytest:

```bash
pip install pytest
pytest tests/ -v                         # both implementations
```

For the real-weights examples:

```bash
pip install -r requirements-optional.txt

# Laptop-scale pair
python examples/hf_assisted_generation.py \
    --target facebook/opt-1.3b --draft facebook/opt-125m --max-new-tokens 60

# The full pair from the write-up (needs ~16 GB of VRAM, ~13 GB download)
python examples/hf_assisted_generation.py

python examples/vllm_speculative.py --variant eagle      # dry run, prints config
```

No API keys are needed anywhere. The Hugging Face example downloads public
checkpoints to your local HF cache; set `HF_HOME` to control where.

## Reading the results

`tokens_per_cost` is the number to look at. Plain autoregressive decoding is
`1.00x` by definition, and everything a variant spends — drafting *and* the
extra verification work a wide tree implies — is in the denominator. The
friendlier-looking `tokens_per_pass` ignores drafting cost entirely, which is
why quoted speedups are often optimistic.

Three effects the comparison script is built to surface:

- **Bigger drafters are not monotonically better.** Acceptance climbs with
  drafter size; throughput peaks and then falls, because the drafter's own
  latency eventually exceeds the tokens it wins.
- **Optimal `gamma` depends on the cost shape.** Variants that pay per drafted
  token have an interior optimum. Medusa and diffusion don't — only acceptance
  decay limits them.
- **Temperature only matters on the sampling path.** Greedy decoding is
  temperature-invariant: arg-max doesn't move. Under speculative sampling, the
  expected acceptance rate is exactly the distribution overlap
  `sum_x min(p, q) = 1 - TV(p, q)`, and the script prints the measured and
  analytic figures side by side.

Two caveats worth stating plainly. The cost constants are modelling choices
picked to land each variant in the regime its literature describes — they are
not measurements, and a different serving stack will reorder the table. And
heavy batching compresses every gain here, because a saturated GPU is already
doing useful work during each decode step; benchmark against your real traffic
shape, not a single-stream microbenchmark.

## Upstream projects and papers

The implementations this study models:

- [EAGLE](https://github.com/SafeAILab/EAGLE) — feature-level drafting
- [Medusa](https://github.com/FasterDecoding/Medusa) — parallel heads and tree attention
- [LayerSkip](https://github.com/facebookresearch/LayerSkip) — early-exit self-speculation
- [vLLM](https://github.com/vllm-project/vllm) — production serving with all of the above
- [Transformers](https://github.com/huggingface/transformers) — `assistant_model` and Universal Assisted Generation

Papers:

- Leviathan, Kalman & Matias, *Fast Inference from Transformers via Speculative Decoding* — [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling* — [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)
- Li et al., *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty* — [arXiv:2401.15077](https://arxiv.org/abs/2401.15077)
- Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads* — [arXiv:2401.10774](https://arxiv.org/abs/2401.10774)
- Elhoushi et al., *LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding* — [arXiv:2404.16710](https://arxiv.org/abs/2404.16710)

## License

MIT
