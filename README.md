# Looped Autoresearch

A fork of [karpathy/autoresearch](https://github.com/karpathy/autoresearch) that replaces the baseline GPT with a **looped transformer implemented from scratch** in `train.py`.

Everything that makes autoresearch useful is unchanged: an AI research agent edits a single training file, runs real 5-minute pretraining experiments on one GPU, checks validation bits-per-byte (`val_bpb`), and keeps only changes that improve the metric. The baseline is now a weight-shared, recurrent-depth transformer instead of a standard stacked GPT.

Upstream context, from [@karpathy](https://github.com/karpathy/autoresearch):

> The idea: give an AI agent a small but real LLM training setup and let it experiment autonomously overnight. It modifies the code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats. You wake up in the morning to a log of experiments and (hopefully) a better model.

## What is a looped transformer?

A normal 8-layer transformer stores 8 distinct blocks. This baseline stores only **4 unique blocks** and applies that same stack **twice**:

```text
tokens ──► token embedding ──► RMSNorm ──► x0
                                           │
           ┌───────────────────────────────┘
           ▼
    for loop r = 0 .. R-1:                  R = 2 loops
        x ← x + loop_embed[r]               learned per-loop vector
        for block b = 0 .. L-1:             L = 4 unique, shared blocks
            s ← r * L + b                   effective layer index, 0..7
            x ← resid_scale[s] * x + x0_scale[s] * x0
            x ← x + Attention_b(RMSNorm(x), window[s], value_embed_b)
            x ← x + MLP_b(RMSNorm(x))
           │
           ▼
    RMSNorm ──► lm_head ──► 15 * tanh(logits / 15)
```

The effective depth is `L * R = 4 * 2 = 8`, the same as upstream. The width is also the same (`512`), so the model does the same amount of matrix work per token while storing about **42% fewer parameters**.

What is shared and what is per-step:

| Component | Count | Shared across loops? |
|---|---|---|
| Attention + MLP blocks (`transformer.h`) | `n_layer` = 4 | **Yes** — one weight set per unique block |
| Value embeddings (`value_embeds`) | on alternating unique blocks | **Yes** — tied to their block |
| Residual and `x0` scalars (`resid_lambdas`, `x0_lambdas`) | `n_effective_layers` = 8 | No — one per effective step |
| Loop embeddings (`loop_embeds`) | `n_loops` = 2 | No — one learned vector per loop |
| Sliding-window schedule (`window_sizes`) | 8 effective entries | No — follows the pattern over effective steps |

`loop_embeds` is zero-initialized, so at initialization the loops are exact weight-shared clones. As training proceeds, each loop learns a different additive vector while per-step residual scalars differentiate the layers further.

Other components, kept from the upstream baseline: RMSNorm, RoPE, QK normalization, value residual embeddings (ResFormer-style), sliding-window attention with pattern `SSSL`, ReLU² MLP, logit softcap at 15, and the fused Muon + AdamW optimizer. Attention uses FlashAttention-3 on CUDA and falls back to PyTorch SDPA on CPU for tests.

## Baseline configuration

| Setting | Value |
|---|---|
| Effective depth (`DEPTH`) | 8 |
| Unique blocks (`n_layer = DEPTH / N_LOOPS`) | 4 |
| Loops (`N_LOOPS`) | 2 |
| Model width | 512 |
| Heads / head dim | 4 / 128 |
| Vocab size | 8192 |
| Context length | 2048 |
| Sliding-window pattern | `SSSL` over effective layers |
| Training time budget | 300 s |
| Total batch size | 2^19 tokens |
| Stored parameters | **29.36 M** (upstream 8-layer GPT: 50.33 M) |
| Estimated FLOPs/token | **239.1 M** (same as upstream 8-layer GPT) |

Stored-parameter breakdown: `wte` 4.19 M, `lm_head` 4.19 M, value embeddings 8.39 M, shared block matrices 12.58 M, `loop_embeds` 1,024, scalars 16.

The FLOP estimate counts shared blocks once per loop and the attention cost once per effective layer. It matches the unlooped 8-layer configuration at the same width.

**Not yet measured:** this repository has not been benchmarked on a GPU here. The first thing to do on a GPU machine is establish the baseline `val_bpb` as described in [`program.md`](program.md).

## Quick start (GPU training)

Requirements: a single NVIDIA GPU (upstream is tuned for H100), Python 3.10+, and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Download data shards and train the BPE tokenizer (one-time, ~2 min)
uv run prepare.py

# 3. Run one baseline experiment (~5 minutes of training)
uv run train.py
```

If you run out of VRAM, lower `DEVICE_BATCH_SIZE` in `train.py` and keep `TOTAL_BATCH_SIZE` divisible by `DEVICE_BATCH_SIZE * MAX_SEQ_LEN` (both are powers of two by default). The training/eval path still requires CUDA; `prepare.py` is unchanged from upstream and is not modified by research experiments.

Expected summary format at the end of a run:

```text
---
val_bpb:          <score>
training_seconds: <seconds>
total_seconds:    <seconds>
peak_vram_mb:     <mb>
mfu_percent:      <percent>
total_tokens_M:   <tokens>
num_steps:        <steps>
num_params_M:     29.4
depth:            8
unique_layers:    4
n_loops:          2
```

## Running the autonomous research loop

Start your coding agent in this repository and point it at `program.md`:

```text
Read program.md and let's kick off a new experiment. Let's do the setup first.
```

`program.md` has been adapted for this project: it keeps the fixed-budget, single-file experimental protocol and adds research directions specific to looped transformers (loop count, loop embeddings/injection, adaptive per-step scalars, step-specific adapters, schedule/optimizer interactions, and scaling effective vs. unique depth). During autonomous runs, the agent should only edit `train.py`; `prepare.py` and `evaluate_bpb` stay fixed.

## CPU tests

The model is importable and testable without a GPU. FlashAttention-3 is loaded lazily, the optimizer falls back to eager steps, and attention uses an SDPA reference path.

```bash
uv run python -m unittest discover -s tests -v
# or, if torch is already installed:
python -m unittest discover -s tests -v
```

The 10 tests cover: config sizing, parameter count and FLOP accounting, weight-sharing execution counts, loop-embedding gradients, causality with mixed sliding windows, GQA + windowed-attention correctness against a reference, a full backward + MuonAdamW optimizer step, and a tiny fixed-batch training run that must reduce loss. CPU tests do **not** replace the real CUDA 5-minute `val_bpb` benchmark.

## Project structure

```text
prepare.py          fixed data prep, tokenizer, dataloader, evaluate_bpb (unchanged upstream)
train.py            looped GPT model, Muon + AdamW optimizer, training loop (agent edits this)
program.md          instructions and research directions for the autonomous agent
tests/test_looped.py CPU unit/regression tests for the looped transformer
pyproject.toml      dependencies
README.md           this file
```

Inherited helper files from upstream (`analysis.ipynb`, `progress.png`, `uv.lock`, `.python-version`) are kept for compatibility with the autoresearch workflow.

## Design notes and caveats

- **Why weight sharing?** In a fixed 5-minute budget, a shared block can receive gradient signal from every loop, which improves parameter efficiency and lets the model trade stored parameters for more effective depth. Whether this baseline beats an unlooped GPT at equal FLOPs is an empirical question for the research loop.
- **Loop count constraint.** `DEPTH` must be divisible by `N_LOOPS`; for example, `DEPTH=8, N_LOOPS=2` gives 4 unique blocks, and `DEPTH=8, N_LOOPS=4` gives 2 unique blocks at the same width. Setting `N_LOOPS=1` recovers the unlooped baseline.
- **Value embeddings** are shared per unique block, not per effective step, to preserve the parameter savings. Making them per-step (or removing them) is a valid follow-up experiment.
- **MFU** uses upstream's H100 bf16 peak constant, so the reported percentage is only meaningful on H100-class hardware.
- **Causality and sliding windows** use the upstream FA3 path on CUDA. The CPU fallback is for tests; `left` means each query attends to at most `left` previous tokens plus itself.

## Attribution and license

Derived from [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) (MIT), which in turn simplifies [`nanochat`](https://github.com/karpathy/nanochat). `prepare.py` and the optimizer/training harness originate there. See [`LICENSE`](LICENSE).
