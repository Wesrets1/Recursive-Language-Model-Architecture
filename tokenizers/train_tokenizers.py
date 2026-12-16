"""Train fine tokenizer F, then coarse tokenizer C by continuing BPE merges.

Usage:
    python tokenizers\\train_tokenizers.py --train-file data\\tinystories_train.txt \
        --out-dir tokenizers --fine-vocab 512 --coarse-vocab 32768
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# Put the project root at the END of sys.path so the local `tokenizers/` folder
# (scripts + artifacts) never shadows the installed Hugging Face `tokenizers` package.
sys.path.append(str(Path(__file__).resolve().parent.parent))
from expansion import build_expansion_table, save_expansion_table  # noqa: E402

SPECIAL_TOKENS = ["<pad>", "<s>", "</s>"]  # ids 0, 1, 2


def _line_iterator(path: str):
    """Yield non-empty lines so the trainer never holds the whole file in memory."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield line


def _count_nonempty_lines(path: str) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def new_byte_bpe() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


def train_fine(train_file: str, vocab_size: int, min_frequency: int) -> Tokenizer:
    tok = new_byte_bpe()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    n = _count_nonempty_lines(train_file)
    tok.train_from_iterator(_line_iterator(train_file), trainer=trainer, length=n)
    return tok


def continue_to_coarse(fine: Tokenizer, train_file: str, vocab_size: int, min_frequency: int) -> Tokenizer:
    """Continue BPE merges from F's saved state toward C's vocabulary size."""
    coarse = Tokenizer.from_str(fine.to_str())
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    n = _count_nonempty_lines(train_file)
    coarse.train_from_iterator(_line_iterator(train_file), trainer=trainer, length=n)
    return coarse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="data/tinystories_train.txt")
    parser.add_argument("--out-dir", default="tokenizers")
    parser.add_argument("--fine-vocab", type=int, default=512)
    parser.add_argument("--coarse-vocab", type=int, default=32768)
    parser.add_argument("--min-frequency", type=int, default=2)
    args = parser.parse_args()

    out = Path(args.out_dir)
    fine_dir = out / "fine"
    coarse_dir = out / "coarse"
    fine_dir.mkdir(parents=True, exist_ok=True)
    coarse_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"Training fine tokenizer (vocab={args.fine_vocab}) on {args.train_file} ...")
    fine = train_fine(args.train_file, args.fine_vocab, args.min_frequency)
    fine_path = fine_dir / "tokenizer.json"
    fine.save(str(fine_path))
    fine_size = fine.get_vocab_size()
    print(f"Fine tokenizer: vocab={fine_size}, time={time.time() - t0:.1f}s -> {fine_path}")
    if fine_size != args.fine_vocab:
        print(f"WARNING: fine vocab reached {fine_size}, target was {args.fine_vocab}")

    t1 = time.time()
    print(f"Continuing merges to coarse tokenizer (vocab={args.coarse_vocab}) ...")
    coarse = continue_to_coarse(fine, args.train_file, args.coarse_vocab, args.min_frequency)
    coarse_path = coarse_dir / "tokenizer.json"
    coarse.save(str(coarse_path))
    coarse_size = coarse.get_vocab_size()
    print(f"Coarse tokenizer: vocab={coarse_size}, time={time.time() - t1:.1f}s -> {coarse_path}")
    if coarse_size != args.coarse_vocab:
        print(f"WARNING: coarse vocab reached {coarse_size}, target was {args.coarse_vocab}")

    table = build_expansion_table(fine_path, coarse_path)
    table_path = out / "coarse_expansions.json"
    save_expansion_table(table, table_path)
    lengths = [len(row) for row in table[fine_size:]]
    print(
        f"Expansion table: {len(table)} entries, {len(lengths)} coarse-only tokens, "
        f"mean fine tokens/coarse token={sum(lengths) / max(1, len(lengths)):.2f}, "
        f"max={max(lengths, default=0)} -> {table_path}"
    )

    # Save a small metadata file for downstream scripts.
    meta = {
        "fine_vocab": fine_size,
        "coarse_vocab": coarse_size,
        "special_tokens": SPECIAL_TOKENS,
        "train_file": args.train_file,
        "min_frequency": args.min_frequency,
    }
    with open(out / "tokenizers_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
