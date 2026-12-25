"""Train the looped transformer on the local DirectML iGPU profile.

This is a scaled-down, byte-level companion to the CUDA `train.py`. It reuses
the exact model and Muon+AdamW optimizer from the repository root, but runs in
the separate torch-directml environment (see igpu/requirements.txt) on a small
TinyShakespeare corpus so the full training loop works on an integrated GPU.

Usage:
    python igpu/prepare.py
    python igpu/train.py
    python igpu/train.py --device cpu --time-budget 30

The resulting val_bpb is bits per byte on TinyShakespeare and is NOT comparable
to the upstream BPE/climbmix val_bpb.
"""

import argparse
import json
import math
import os
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

# DirectML falls back to CPU for a few eager optimizer ops (e.g. lerp_) and
# warns once per op. Those fallbacks are expected in this local profile.
warnings.filterwarnings("ignore", message=".*not currently supported on the DML backend.*")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train import GPT, build_model_config  # noqa: E402  (path setup must come first)

# ---------------------------------------------------------------------------
# Local DirectML profile
# ---------------------------------------------------------------------------

# Model architecture (same width rule as train.py: width = DEPTH * 64)
DEPTH = 4              # effective depth = unique layers * N_LOOPS
N_LOOPS = 2            # shared blocks applied twice -> 2 unique blocks, width 256
SEQ_LEN = 256
VOCAB_SIZE = 256       # byte-level tokenizer (0..255)

# Optimization (same recipe/schedules as the CUDA baseline)
TOTAL_BATCH_SIZE = 8192  # tokens per optimizer step
DEVICE_BATCH_SIZE = 8    # micro-batch -> 2048 tokens; 4 gradient accumulation steps
EMBEDDING_LR = 0.6
UNEMBEDDING_LR = 0.004
MATRIX_LR = 0.04
SCALAR_LR = 0.5
WEIGHT_DECAY = 0.2
ADAM_BETAS = (0.8, 0.95)
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0

# Fixed time budget in seconds. Initial warmup steps are excluded from timing.
TIME_BUDGET = 300
WARMUP_STEPS = 3
EVAL_BATCH_SIZE = 8

DEFAULT_DATA_DIR = Path(os.environ.get(
    "LOOPED_AUTORESEARCH_IGPU_DIR",
    Path.home() / ".cache" / "looped-autoresearch" / "igpu",
))


# ---------------------------------------------------------------------------
# Device and data helpers
# ---------------------------------------------------------------------------

def select_device(requested="auto"):
    """Return (torch_device, label). Prefer DirectML when requested/available."""
    if requested in ("auto", "directml"):
        try:
            import torch_directml
        except ImportError:
            torch_directml = None
        if torch_directml is not None and torch_directml.is_available():
            device = torch_directml.device()
            name = torch_directml.device_name(0).replace("\x00", "").strip()
            return device, f"directml ({name})"
        message = (
            "DirectML is not available. Create the iGPU environment first:\n"
            "  uv venv --python 3.12 .venv-igpu\n"
            "  uv pip install --python .venv-igpu/Scripts/python.exe -r igpu/requirements.txt"
        )
        if requested == "directml":
            raise SystemExit(message)
        print("DirectML is not available; falling back to CPU.")
    return torch.device("cpu"), "cpu"


def load_data(data_dir):
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"
    if not train_path.exists() or not val_path.exists():
        raise SystemExit(
            f"Local iGPU data not found in {data_dir}. Run: python igpu/prepare.py"
        )
    train_data = np.memmap(train_path, dtype=np.uint8, mode="r")
    val_data = np.memmap(val_path, dtype=np.uint8, mode="r")
    if len(train_data) <= SEQ_LEN + 1 or len(val_data) <= SEQ_LEN + 1:
        raise SystemExit("Local data is too small for SEQ_LEN; re-run igpu/prepare.py")
    return train_data, val_data


def make_batch(data, starts, seq_len):
    """Build int64 (x, y) CPU tensors from byte offsets; each target is one byte."""
    starts = [int(s) for s in starts]
    x = np.stack([data[s:s + seq_len] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1:s + 1 + seq_len] for s in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def sample_train_batch(data, batch_size, seq_len, rng, device):
    starts = rng.integers(0, len(data) - seq_len, size=batch_size)
    x, y = make_batch(data, starts, seq_len)
    return x.to(device), y.to(device)


@torch.no_grad()
def evaluate_bpb(model, data, seq_len, batch_size, device):
    """Bits per byte over all non-overlapping byte windows of the validation split."""
    n_windows = (len(data) - 1) // seq_len
    if n_windows == 0:
        raise SystemExit("Validation split is shorter than one sequence")
    total_nats = 0.0
    total_bytes = 0
    was_training = model.training
    model.eval()
    for window_start in range(0, n_windows, batch_size):
        count = min(batch_size, n_windows - window_start)
        starts = [(window_start + i) * seq_len for i in range(count)]
        x, y = make_batch(data, starts, seq_len)
        x, y = x.to(device), y.to(device)
        loss_sum = model(x, y, reduction="sum")
        total_nats += loss_sum.item()
        total_bytes += y.numel()
    if was_training:
        model.train()
    return total_nats / (math.log(2) * total_bytes)


# ---------------------------------------------------------------------------
# Schedules (identical form to train.py)
# ---------------------------------------------------------------------------

def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC


def get_muon_momentum(step):
    frac = min(step / 300, 1)
    return (1 - frac) * 0.85 + frac * 0.95


def get_weight_decay(progress):
    return WEIGHT_DECAY * (1 - progress)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Local DirectML iGPU looped-transformer training")
    parser.add_argument("--device", choices=["auto", "directml", "cpu"], default="auto",
                        help="auto prefers DirectML and falls back to CPU")
    parser.add_argument("--time-budget", type=float, default=TIME_BUDGET,
                        help="training seconds after warmup exclusion (default: %(default)s)")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()

    if args.time_budget <= 0:
        raise SystemExit("--time-budget must be positive")

    t_start = time.perf_counter()
    torch.manual_seed(42)
    device, device_label = select_device(args.device)

    data_dir = args.data_dir.expanduser()
    train_data, val_data = load_data(data_dir)
    meta_path = data_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("vocab_size") != VOCAB_SIZE:
            raise SystemExit(
                f"Data vocabulary ({meta.get('vocab_size')}) != VOCAB_SIZE ({VOCAB_SIZE}); "
                "re-run igpu/prepare.py"
            )

    config = build_model_config(DEPTH, N_LOOPS, VOCAB_SIZE, SEQ_LEN)
    print(f"Device: {device_label}")
    print(f"Model config: {asdict(config)}")
    print(
        f"Looped transformer: {config.n_layer} unique blocks x {config.n_loops} loops "
        f"= {config.n_effective_layers} effective layers"
    )

    # DirectML does not support bfloat16, so this local profile trains in fp32.
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights(embed_dtype=torch.float32)
    model = model.to(device)

    param_counts = model.num_scaling_params()
    print("Parameter counts:")
    for key, value in param_counts.items():
        print(f"  {key:24s}: {value:,}")
    num_params = param_counts["total"]
    num_flops_per_token = model.estimate_flops()
    print(f"Estimated FLOPs per token: {num_flops_per_token:e}")

    tokens_per_batch = DEVICE_BATCH_SIZE * SEQ_LEN
    if TOTAL_BATCH_SIZE % tokens_per_batch != 0:
        raise SystemExit(
            f"TOTAL_BATCH_SIZE ({TOTAL_BATCH_SIZE}) must be divisible by "
            f"DEVICE_BATCH_SIZE * SEQ_LEN ({tokens_per_batch})"
        )
    grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_batch

    optimizer = model.setup_optimizer(
        unembedding_lr=UNEMBEDDING_LR,
        embedding_lr=EMBEDDING_LR,
        scalar_lr=SCALAR_LR,
        adam_betas=ADAM_BETAS,
        matrix_lr=MATRIX_LR,
        weight_decay=WEIGHT_DECAY,
    )

    rng = np.random.default_rng(42)
    print(f"Train bytes: {len(train_data):,} | Val bytes: {len(val_data):,}")
    print(f"Time budget: {args.time_budget}s (after {WARMUP_STEPS} warmup steps)")
    print(f"Gradient accumulation steps: {grad_accum_steps} | Batch tokens: {TOTAL_BATCH_SIZE}")
    print("NOTE: local byte-level TinyShakespeare val_bpb is NOT comparable to upstream CUDA val_bpb.")

    smooth_train_loss = 0.0
    total_training_time = 0.0
    step = 0

    while True:
        t0 = time.perf_counter()
        for _ in range(grad_accum_steps):
            x, y = sample_train_batch(train_data, DEVICE_BATCH_SIZE, SEQ_LEN, rng, device)
            micro_loss = model(x, y)
            train_loss = micro_loss.detach()
            (micro_loss / grad_accum_steps).backward()

        progress = min(total_training_time / args.time_budget, 1.0)
        lrm = get_lr_multiplier(progress)
        muon_momentum = get_muon_momentum(step)
        muon_weight_decay = get_weight_decay(progress)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group["kind"] == "muon":
                group["momentum"] = muon_momentum
                group["weight_decay"] = muon_weight_decay
        optimizer.step()
        model.zero_grad(set_to_none=True)

        # Copying the scalar to the host also synchronizes the DirectML queue,
        # so dt includes the optimizer step as well as forward/backward.
        train_loss_f = train_loss.item()
        dt = time.perf_counter() - t0

        if math.isnan(train_loss_f) or train_loss_f > 100:
            print("FAIL")
            raise SystemExit(1)

        if step >= WARMUP_STEPS:
            total_training_time += dt

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
        pct_done = 100 * progress
        tok_per_sec = int(TOTAL_BATCH_SIZE / dt) if dt > 0 else 0
        remaining = max(0.0, args.time_budget - total_training_time)
        print(
            f"\rstep {step:04d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | "
            f"lrm: {lrm:.2f} | dt: {dt * 1000:.0f}ms | tok/sec: {tok_per_sec:,} | "
            f"remaining: {remaining:.0f}s    ",
            end="", flush=True,
        )
        step += 1

        if step > WARMUP_STEPS and total_training_time >= args.time_budget:
            break

    print()

    total_tokens = step * TOTAL_BATCH_SIZE
    val_bpb = evaluate_bpb(model, val_data, SEQ_LEN, EVAL_BATCH_SIZE, device)
    t_end = time.perf_counter()

    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_end - t_start:.1f}")
    print(f"total_tokens_M:   {total_tokens / 1e6:.3f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {num_params / 1e6:.2f}")
    print(f"depth:            {DEPTH}")
    print(f"unique_layers:    {config.n_layer}")
    print(f"n_loops:          {config.n_loops}")
    print(f"seq_len:          {SEQ_LEN}")
    print(f"batch_tokens:     {TOTAL_BATCH_SIZE}")
    print(f"device:           {device_label}")


if __name__ == "__main__":
    main()
