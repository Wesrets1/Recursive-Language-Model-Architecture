"""Download TinyStories and write plain-text train/validation files.

Uses a bounded slice of the dataset (default: 100k stories) so the tokenizer
and training runs stay fast on consumer hardware. One story per line, with
internal newlines replaced by spaces so line-based streaming works.

Usage:
    python data\\prepare_tinystories.py --max-train 100000 --max-val 5000
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _clean(text: str) -> str:
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="roneneldan/TinyStories")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--max-train", type=int, default=100_000)
    parser.add_argument("--max-val", type=int, default=5_000)
    args = parser.parse_args()

    from datasets import load_dataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # streaming=True: rows are downloaded as they are consumed, so we only
    # touch as many stories as we actually write.
    train = load_dataset(args.dataset, split="train", streaming=True)
    val = load_dataset(args.dataset, split="validation", streaming=True)

    train_path = out_dir / "tinystories_train.txt"
    with open(train_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(train):
            if i >= args.max_train:
                break
            f.write(_clean(row["text"]) + "\n")
    print(f"Wrote {min(i + 1, args.max_train)} train stories -> {train_path}")

    val_path = out_dir / "tinystories_val.txt"
    with open(val_path, "w", encoding="utf-8") as f:
        for i, row in enumerate(val):
            if i >= args.max_val:
                break
            f.write(_clean(row["text"]) + "\n")
    print(f"Wrote {min(i + 1, args.max_val)} validation stories -> {val_path}")


if __name__ == "__main__":
    main()
