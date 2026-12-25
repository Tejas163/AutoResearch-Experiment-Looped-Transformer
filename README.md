# Looped Autoresearch

A fork of [karpathy/autoresearch](https://github.com/karpathy/autoresearch) that replaces the baseline GPT with a **looped transformer implemented from scratch** in `train.py`.

Everything that makes autoresearch useful is unchanged: an AI research agent edits a single training file, runs real 5-minute pretraining experiments on one GPU, checks validation bits-per-byte (`val_bpb`), and keeps only changes that improve the metric. The baseline is now a weight-shared, recurrent-depth transformer instead of a standard stacked GPT. The upstream 5-minute benchmark requires an NVIDIA CUDA GPU; an optional DirectML profile in [`igpu/`](igpu/) runs the same model locally on Windows integrated GPUs with a separate, non-comparable byte-level score.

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

Other components, kept from the upstream baseline: RMSNorm, RoPE, QK normalization, value residual embeddings (ResFormer-style), sliding-window attention with pattern `SSSL`, ReLU² MLP, logit softcap at 15, and the fused Muon + AdamW optimizer. Attention uses FlashAttention-3 on CUDA and falls back to PyTorch SDPA on CPU tests and the DirectML profile.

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

**CUDA baseline not yet measured:** this repository has not been benchmarked on an NVIDIA CUDA GPU here. Establish the upstream baseline `val_bpb` on a CUDA machine as described in [`program.md`](program.md). The optional DirectML iGPU profile has its own byte-level baseline below; those numbers are not comparable.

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

If you run out of VRAM, lower `DEVICE_BATCH_SIZE` in `train.py` and keep `TOTAL_BATCH_SIZE` divisible by `DEVICE_BATCH_SIZE * MAX_SEQ_LEN` (both are powers of two by default). This full upstream training/eval path requires CUDA; `prepare.py` is unchanged from upstream and is not modified by research experiments. For a Windows machine with only an integrated GPU, see the DirectML path below.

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

## Running on an integrated GPU with DirectML (Windows)

The upstream `train.py` path is CUDA + FlashAttention-3 and cannot use an AMD/Intel integrated GPU. The optional [`igpu/`](igpu/) profile runs the same looped model and Muon + AdamW optimizer through PyTorch DirectML instead.

What is different in this local profile:

- **Separate environment:** `torch-directml` pins `torch==2.4.1` + `torchvision==0.19.1`; it must not be installed into the CUDA `.venv`.
- **Smaller model and data:** TinyShakespeare at byte level (vocab 256, random 90/10 train/val split), `DEPTH=4`, `N_LOOPS=2` → 2 unique blocks, width 256, effective depth 4, sequence 256, 1.77M parameters.
- **FP32 and eager execution:** DirectML does not support bfloat16 or `torch.compile`; the local profile initializes all weights/buffers in float32 and uses the SDPA attention fallback plus eager optimizer steps.
- **Different metric:** `val_bpb` is bits per byte on TinyShakespeare. It is useful for comparing local experiments against *each other*, but is **not comparable** to the upstream BPE/climbmix `val_bpb`.

Setup (PowerShell, from the repository root):

```powershell
uv venv --python 3.12 .venv-igpu
uv pip install --python .venv-igpu\Scripts\python.exe -r igpu\requirements.txt

# Download TinyShakespeare and write train.bin / val.bin to ~/.cache/looped-autoresearch/igpu/
.venv-igpu\Scripts\python.exe igpu\prepare.py

# 5-minute local baseline on the DirectML GPU
.venv-igpu\Scripts\python.exe igpu\train.py
```

Useful options for the local trainer:

```powershell
# Short smoke run
.venv-igpu\Scripts\python.exe igpu\train.py --time-budget 30

# CPU fallback (same local profile, for debugging)
.venv-igpu\Scripts\python.exe igpu\train.py --device cpu --time-budget 30

# Use an explicit data directory
.venv-igpu\Scripts\python.exe igpu\train.py --data-dir C:\path\to\igpu-data
```

The profile is tuned for the test machine's AMD Radeon integrated graphics (Ryzen 5 7530U, 15.4 GB shared memory): roughly 2.2–2.7 s per optimizer step and ~3.5–3.9k tokens/sec in FP32; evaluation adds about 15 s. On other iGPUs, reduce `DEVICE_BATCH_SIZE`, `SEQ_LEN`, or `DEPTH`/`N_LOOPS` at the top of [`igpu/train.py`](igpu/train.py) if it runs out of memory or is too slow.

After training, `igpu/train.py` prints the same-style summary (`val_bpb`, `training_seconds`, `total_tokens_M`, `num_steps`, `num_params_M`, `depth`, `unique_layers`, `n_loops`, plus `device`). To use the autonomous loop on this machine instead of CUDA, follow the "Local DirectML iGPU mode" section in [`program.md`](program.md).

### Measured local iGPU baseline

Untouched `igpu/train.py` run on this machine (Windows 11, AMD Radeon(TM) Graphics integrated in Ryzen 5 7530U, `torch 2.4.1` + `torch-directml 0.2.5.dev240914`) for the local 300-second budget:

| Metric | Value |
|---|---|
| Local byte-level `val_bpb` (TinyShakespeare) | **2.496166** |
| `training_seconds` | 301.5 |
| `total_seconds` | 319.9 |
| `num_steps` | 131 |
| `total_tokens_M` | 1.073 |
| `num_params_M` | 1.77 |
| `depth` / `unique_layers` / `n_loops` | 4 / 2 / 2 |
| Device | `directml (AMD Radeon (TM) Graphics)` |

This is a local-only reference point for testing changes on this machine. It is **not** an upstream `val_bpb` result and cannot be compared to CUDA BPE/climbmix runs; the CUDA baseline is still unmeasured here.

**DirectML stability note:** `torch-directml` is an experimental build. During setup, a few long local runs exited silently with code `-1` and no Python traceback or summary. A run is only a valid measurement if it reaches the `---` summary with `val_bpb:`; otherwise treat it as a crash, inspect the end of the run log, and retry once before drawing conclusions about the experiment.

## Running the autonomous research loop

Start your coding agent in this repository and point it at `program.md`:

```text
Read program.md and let's kick off a new experiment. Let's do the setup first.
```

`program.md` has been adapted for this project: it keeps the fixed-budget, single-file experimental protocol and adds research directions specific to looped transformers (loop count, loop embeddings/injection, adaptive per-step scalars, step-specific adapters, schedule/optimizer interactions, and scaling effective vs. unique depth). During autonomous CUDA runs, the agent should only edit `train.py`; in local DirectML runs, portable model/optimizer edits go in `train.py` and profile constants go in `igpu/train.py`. `prepare.py`, `igpu/prepare.py`, and `evaluate_bpb` stay fixed.

## CPU tests

The model is importable and testable without a GPU. FlashAttention-3 is loaded lazily, the optimizer falls back to eager steps, and attention uses an SDPA reference path.

```bash
uv run python -m unittest discover -s tests -v
# or, if torch is already installed:
python -m unittest discover -s tests -v
```

The 11 tests cover: config sizing, parameter count and FLOP accounting, weight-sharing execution counts, loop-embedding gradients, float32 initialization for the DirectML profile, causality with mixed sliding windows, GQA + windowed-attention correctness against a reference, a full backward + MuonAdamW optimizer step, and a tiny fixed-batch training run that must reduce loss. They pass under both the main environment (torch 2.15) and `.venv-igpu` (torch 2.4.1). CPU tests do **not** replace the real CUDA 5-minute `val_bpb` benchmark.

## Project structure

```text
prepare.py               fixed data prep, tokenizer, dataloader, evaluate_bpb (unchanged upstream)
train.py                 looped GPT model, Muon + AdamW optimizer, CUDA training loop (agent edits this)
program.md               instructions and research directions for the autonomous agent
igpu/prepare.py          TinyShakespeare byte-level download/split for the DirectML iGPU profile
igpu/train.py            local DirectML/CPU trainer reusing the model + optimizer from train.py
igpu/requirements.txt    torch 2.4.1 + torch-directml environment for the iGPU profile
tests/test_looped.py     CPU unit/regression tests for the looped transformer
pyproject.toml           CUDA environment dependencies
README.md                this file
```

Inherited helper files from upstream (`analysis.ipynb`, `progress.png`, `uv.lock`, `.python-version`) are kept for compatibility with the autoresearch workflow.

## Design notes and caveats

- **Why weight sharing?** In a fixed 5-minute budget, a shared block can receive gradient signal from every loop, which improves parameter efficiency and lets the model trade stored parameters for more effective depth. Whether this baseline beats an unlooped GPT at equal FLOPs is an empirical question for the research loop.
- **Loop count constraint.** `DEPTH` must be divisible by `N_LOOPS`; for example, `DEPTH=8, N_LOOPS=2` gives 4 unique blocks, and `DEPTH=8, N_LOOPS=4` gives 2 unique blocks at the same width. Setting `N_LOOPS=1` recovers the unlooped baseline.
- **Value embeddings** are shared per unique block, not per effective step, to preserve the parameter savings. Making them per-step (or removing them) is a valid follow-up experiment.
- **MFU** uses upstream's H100 bf16 peak constant, so the reported percentage is only meaningful on H100-class hardware.
- **Causality and sliding windows** use the upstream FA3 path on CUDA. The CPU fallback is for tests; `left` means each query attends to at most `left` previous tokens plus itself. On DirectML the same fallback runs in FP32 and `MuonAdamW` keeps its scalar state tensors on the DML device; a few optimizer ops fall back to CPU internally, which is expected.
- **DirectML is FP32 and single-GPU only.** No bfloat16, no `torch.compile`, no MFU number, and no upstream dataset/eval. It is a local development path, not a replacement for CUDA benchmarking. Its experimental runtime can occasionally exit silently without a summary; only trust runs that print the complete summary.

## Attribution and license

Derived from [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) (MIT), which in turn simplifies [`nanochat`](https://github.com/karpathy/nanochat). `prepare.py` and the optimizer/training harness originate there. See [`LICENSE`](LICENSE).
