"""Prepare a small byte-level dataset for the DirectML iGPU profile.

Downloads TinyShakespeare (Karpathy's char-rnn copy of the public-domain text),
splits it into train/validation byte streams, and saves raw uint8 files in:

    ~/.cache/looped-autoresearch/igpu/

This local dataset is intentionally tiny and byte-tokenized. It is NOT the
upstream BPE/climbmix dataset, so local val_bpb numbers are not comparable to
the CUDA autoresearch baseline. It exists so the looped model can be trained
end-to-end on a machine without an NVIDIA GPU.

Usage:
    python igpu/prepare.py
    python igpu/prepare.py --val-fraction 0.1
"""

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEFAULT_DATA_DIR = Path(os.environ.get(
    "LOOPED_AUTORESEARCH_IGPU_DIR",
    Path.home() / ".cache" / "looped-autoresearch" / "igpu",
))
VOCAB_SIZE = 256  # raw bytes


def download_bytes(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "looped-autoresearch-igpu/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def main():
    parser = argparse.ArgumentParser(description="Prepare the local byte-level iGPU dataset")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    if not 0.0 < args.val_fraction < 1.0:
        raise SystemExit("--val-fraction must be between 0 and 1")

    data_dir = args.data_dir.expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    text_path = data_dir / "tinyshakespeare.txt"
    train_path = data_dir / "train.bin"
    val_path = data_dir / "val.bin"

    if text_path.exists():
        raw = text_path.read_bytes()
        print(f"Using cached text: {text_path}")
    else:
        print(f"Downloading {DATA_URL}")
        try:
            raw = download_bytes(DATA_URL)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise SystemExit(
                f"Could not download the dataset: {exc}\n"
                f"Place the text manually at {text_path} and rerun this script."
            ) from exc
        if len(raw) < 100_000:
            raise SystemExit(f"Downloaded file is unexpectedly small ({len(raw)} bytes)")
        text_path.write_bytes(raw)
        print(f"Saved {len(raw):,} bytes to {text_path}")

    split = int(len(raw) * (1.0 - args.val_fraction))
    train_raw = raw[:split]
    val_raw = raw[split:]
    train_path.write_bytes(train_raw)
    val_path.write_bytes(val_raw)

    meta = {
        "dataset": "tinyshakespeare",
        "source_url": DATA_URL,
        "tokenizer": "byte",
        "vocab_size": VOCAB_SIZE,
        "total_bytes": len(raw),
        "train_bytes": len(train_raw),
        "val_bytes": len(val_raw),
        "val_fraction": args.val_fraction,
    }
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"Data directory: {data_dir}")
    for name in ("train.bin", "val.bin"):
        size = (data_dir / name).stat().st_size
        print(f"  {name}: {size:,} bytes")
    print("Done. Ready for: python igpu/train.py")


if __name__ == "__main__":
    main()
