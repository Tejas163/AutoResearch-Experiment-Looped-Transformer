# Looped Autoresearch

This is an experiment to have an LLM do its own research on a **looped transformer** under the autoresearch fixed-budget protocol.

The baseline in `train.py` is a weight-shared transformer: 4 unique blocks are applied in 2 loops for an effective depth of 8. The research question is not just "tune hyperparameters," but "what is the best way to spend a fixed 5-minute pretraining budget with a recurrent-depth, weight-shared model?"

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — architecture, diagrams, parameter/FLOP accounting, and intended workflow. Do not rewrite it to market an unverified result.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Read-only.
   - `train.py` — the only file you edit. Contains the looped GPT model, optimizer, hyperparameters, and training loop.
   - `tests/test_looped.py` — optional CPU guardrails. Run `python -m unittest discover -s tests -v` when useful; do not edit tests to hide a failure.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`. Actual training and `evaluate_bpb` require a CUDA GPU. If this machine has no NVIDIA GPU, stop and use "Local DirectML iGPU mode" below instead.
5. **Initialize `results.tsv`**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Local DirectML iGPU mode (no NVIDIA GPU)

Use this mode only when the machine has no CUDA GPU but has a DirectX 12 GPU that works with `torch-directml`. It runs the same looped model and Muon + AdamW optimizer on a smaller local profile. **Local `val_bpb` is byte-level TinyShakespeare bits per byte and is NOT comparable to the upstream BPE/climbmix/CUDA `val_bpb`.** Keep local and CUDA experiments on separate branches and result files; never compare or merge their scores.

### Local setup

The environment and dataset are prepared once by the human (the agent does not install packages or replace the dataset):

```powershell
uv venv --python 3.12 .venv-igpu
uv pip install --python .venv-igpu\Scripts\python.exe -r igpu\requirements.txt
.venv-igpu\Scripts\python.exe igpu\prepare.py
```

Then, for an autonomous local run:

1. Create a separate branch from the current baseline, e.g. `autoresearch/<tag>-igpu` (not an upstream CUDA branch).
2. Verify the local data exists in `~/.cache/looped-autoresearch/igpu/` (`train.bin`, `val.bin`, `meta.json`). If not, ask the human to run `igpu/prepare.py`.
3. Initialize `results_igpu.tsv` with its header row: `commit`, `val_bpb`, `status`, `description` (tab-separated). It records local-only results; `results.tsv` remains for real CUDA runs.
4. Run the untouched local baseline first to establish the local reference score. On the reference machine (Ryzen 5 7530U Radeon iGPU), the untouched local baseline scored `2.496166` local `val_bpb` in 131 steps / 301.5 s training (319.9 s total); see `README.md` for the hardware table. If your score differs wildly, confirm the profile and local data are unmodified.

### What may be edited locally

- Prefer portable model/optimizer changes in `train.py`; local profile constants and local training-loop changes go in `igpu/train.py`.
- Both `train.py` tests (`python -m unittest discover -s tests -v`) and the real local training command must keep working. Do not edit tests to hide a failure.
- **Read-only:** `prepare.py`, `igpu/prepare.py`, the local dataset/split/metric, and `tests/`. Do not change the evaluation protocol, byte tokenizer, or data split to move the goalposts. Do not add dependencies; use `.venv-igpu` as prepared.
- Local profile at baseline: effective `DEPTH=4`, `N_LOOPS=2` → 2 unique blocks, width 256, sequence length 256, vocab 256, batch 8192 tokens, ~1.77M parameters. The fixed budget is 300 seconds after 3 warmup steps, in FP32 on the DirectML device. DirectML does not support bfloat16 or `torch.compile`; those fallbacks are part of the local profile, not bugs.
- Keep the model looped by default (shared blocks applied recurrently). Local score wins are hypotheses about the looped architecture until confirmed by a CUDA run under the real protocol.

### Local experiment loop

The overall commit/keep/discard discipline is the same as the CUDA loop below, with these substitutions:

```powershell
# From the repository root, on the autoresearch/<tag>-igpu branch
New-Item -ItemType Directory -Force results | Out-Null
cmd /c ".venv-igpu\Scripts\python.exe igpu\train.py > results\igpu_run.log 2>&1"
Select-String -Path results\igpu_run.log -Pattern '^val_bpb:|^total_seconds:|^num_steps:|^num_params_M:|^depth:|^unique_layers:|^n_loops:|^device:'
```

- Each run trains for a fixed **300 seconds** of local training time (plus warmup and evaluation; expect roughly 5-6 minutes wall clock). A valid run must end with the `---` summary containing `val_bpb:`. If it exits without that summary, inspect the tail of `results\igpu_run.log` (stdout and stderr are both captured there). The experimental `torch-directml` build occasionally exits silently with code `-1`; treat that as an infrastructure crash and retry the same commit once before logging it as a crash. If it truly crashes repeatedly, exceeds 10 minutes, or reaches `FAIL`, treat it as a failed experiment as in the CUDA loop.
- Log the result in `results_igpu.tsv` (not committed): `commit`, local `val_bpb` (use `0.000000` for crashes), `keep` / `discard` / `crash`, and a short description including local profile details if you changed depth/width/loops.
- Keep the commit only if local `val_bpb` improves and tests pass; otherwise reset to the previous commit and discard. Never leave `results_igpu.tsv` or logs tracked.
- The local loop is for developing and sanity-checking ideas on this machine. To claim an upstream contribution, copy the portable changes to a CUDA branch and establish a real 5-minute CUDA baseline and result separately.

## Experimentation

The commands in this section are for a CUDA GPU. On a machine with no CUDA GPU, use the local DirectML commands above instead; the upstream protocol (fixed 5-minute training, single editable training file, held-out `val_bpb`, keep only improvements) still applies.

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything in it is fair game: loop count, unique depth, width, loop embeddings and injection, residual/`x0` scalars, value embeddings, attention/window schedule, optimizer, hyperparameters, batch size, training loop, etc.
- Keep the model looped by default: the core research object is a shared block stack applied recurrently. You may use `N_LOOPS = 1` or a hybrid as an explicit control, and you may discover that a different sharing layout is better, but do not accidentally (or silently) turn the project back into the unmodified unlooped baseline without logging that.
- Redesign the internal module APIs in `train.py` if an idea requires it. If that breaks `tests/test_looped.py`, note it; do not edit the tests.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc.).
- Modify `evaluate_bpb`, the evaluation harness, `TOTAL_BATCH_SIZE` accounting in `prepare.py`, or anything outside `train.py` to move the goalposts. The metric must remain the same.
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml` (plus Python's standard library).
- Break the final summary output. It must still print `val_bpb:`, `training_seconds:`, `peak_vram_mb:`, `depth:`, `unique_layers:`, and `n_loops:` lines exactly as the baseline does.

**The goal is simple: get the lowest `val_bpb`.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything in `train.py` is fair game. The only constraint is that the code runs without crashing and finishes within the time budget.

**Fair comparison:** Lower `val_bpb` is always better, but remember that the baseline saves parameters by sharing blocks. Track both the score and the effective compute. A win at the same effective FLOPs and less VRAM is stronger; a win achieved by simply adding many parameters or breaking the fixed budget rules is not allowed. `DEPTH` must stay a positive multiple of `N_LOOPS` in the baseline `build_model_config`.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful `val_bpb` gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 `val_bpb` improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 `val_bpb` improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first run**: Your very first run should always be to establish the baseline, so run the training script as is. Record it in `results.tsv` as `keep` with description `baseline`.

## Research directions for the looped baseline

These are starting points, not a script. Generate your own hypotheses, measure one change at a time where practical, and keep what wins.

1. **Loop geometry and parameter/compute allocation**: baseline is 4 unique blocks × 2 loops at width 512. Explore 2×4, 8×1 (control), 6×3, 12×3, wider/narrower with different `DEPTH`/`N_LOOPS`, keeping effective compute and FLOP accounting in view. Does the fixed budget prefer more effective depth, more width, or more unique blocks?
2. **How loops are told apart**: `loop_embeds` is zero-init and added at the start of each loop. Try different scales/init/LRs, per-loop gating, adding the loop signal inside every block, or conditioning norms on loop index. Does specialization emerge, or is the extra state just hurting optimization?
3. **Breaking weight-share symmetry cheaply**: per-loop or per-effective-step low-rank adapters (LoRA-style rank-1/2 factors), per-step diagonal/scale modulations, or step-specific LayerNorm/RMSNorm gains. These add few parameters compared with a full unique block.
4. **Input injection and residual geometry**: `x0_lambdas` and `resid_lambdas` are per effective layer. Try more/less `x0` injection in later loops, residual scaling at loop boundaries, layer-scale schedules, or an input-dependent gate. Watch for residual blow-up when the stack is applied repeatedly.
5. **Value embeddings**: the baseline shares value embeddings per unique block. Test removing them, sharing one across all blocks, per-loop value embeddings, or different VE gate placements.
6. **Window schedule**: `WINDOW_PATTERN` is indexed over effective layers (`SSSL` baseline). Try patterns suited to recurrence (e.g. shorter windows in early loops and full context later), or all-`L`/all-`S` controls.
7. **Optimizer and loop-shared gradients**: shared blocks receive summed gradient contributions from every loop. Tune `MATRIX_LR`, `EMBEDDING_LR` for `loop_embeds`, `SCALAR_LR`, Muon momentum, weight decay, batch size, and warmup/warmdown. Consider whether per-loop gradient scaling is needed.
8. **Stability and effective-depth regularization**: repeated application can amplify residual updates. Test zero-init vs small-init output projections at loop boundaries, depth-dependent residual scaling, logit softcap, or QK-norm placement. Also test whether leaving the last loop unshared or clamping loop count matters.
9. **Train-time vs eval-time structure**: e.g. stochastic loop count, loop dropout, or checking whether a model trained with more loops degrades with fewer. Any compute benefit must show up as lower `val_bpb` under the same 5-minute training budget; do not spend eval compute outside the fixed protocol.

Always re-run the baseline if you materially change the interpretation of `DEPTH`, `N_LOOPS`, or the output schema. Only trust changes that improve `val_bpb` under the real CUDA run; CPU tests are sanity checks, not evidence of quality.

## Output format

Once the script finishes it prints a summary like this:

```text
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     29.4
depth:            8
unique_layers:    4
n_loops:          2
```

Note that the script is configured to always stop after 5 minutes, so depending on the computing platform of this computer the numbers might look different. You can extract the key metrics from the log file:

```bash
grep "^val_bpb:" run.log
grep "^peak_vram_mb:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```text
commit	val_bpb	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. val_bpb achieved (e.g. 1.234567) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 12.3 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```text
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline: 4 unique blocks x 2 loops
b2c3d4e	0.993200	44.2	keep	per-loop input-dependent gate on loop embeddings
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

For architecture ideas that change parameter count or loop structure substantially, mention the key numbers in the description (e.g. `2x4 loops, 17M params`). Keep `results.tsv` untracked; do not commit it.

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on.
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit.
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use `tee` or let output flood your context).
5. Read out the results: `grep "^val_bpb:\|^peak_vram_mb:\|^unique_layers:\|^n_loops:" run.log`.
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up on that idea.
7. Record the results in the TSV (NOTE: do not commit the `results.tsv` file, leave it untracked by git).
8. If `val_bpb` improved (lower), you "advance" the branch, keeping the git commit.
9. If `val_bpb` is equal or worse, you `git reset` back to where you started.

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ a few seconds for startup and eval overhead). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the TSV, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — revisit the research directions above, combine previous near-misses, re-read the code for new angles, and test more radical looped-architecture changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each experiment takes you ~5 minutes then you can run approx 12/hour, for a total of about 100 over the duration of the average human sleep. The user then wakes up to experimental results, all completed by the agent while they slept!
