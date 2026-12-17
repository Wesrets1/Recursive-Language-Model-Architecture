"""Tokenized shard dataset for causal LM training.

Stories are encoded by the given tokenizer and concatenated into one long id
stream separated by <s> story </s>. Training samples are random windows of
`block_size + 1` ids; the next-token target is the input shifted by one.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from shared import TokenizerWrapper


def build_token_stream(
    text_file: str,
    tokenizer: TokenizerWrapper,
    max_stories: int | None = None,
) -> np.ndarray:
    ids: list[int] = []
    with open(text_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_stories is not None and i >= max_stories:
                break
            story = line.strip()
            if not story:
                continue
            ids.append(tokenizer.bos_id)
            ids.extend(tokenizer.encode(story))
            ids.append(tokenizer.eos_id)
    return np.asarray(ids, dtype=np.int32)


def build_token_stream_jsonl(path: str, tokenizer: TokenizerWrapper, max_docs: int | None = None,
                             batch: int = 512) -> np.ndarray:
    """Tokenize a JSONL file (one JSON string per document) into <s> doc </s> ... Uses batched
    encoding, which is much faster than one call per line."""
    import json

    chunks: list[np.ndarray] = []
    pending: list[str] = []

    def flush():
        for enc in tokenizer.raw.encode_batch(pending):
            chunks.append(np.asarray([tokenizer.bos_id, *enc.ids, tokenizer.eos_id], dtype=np.int32))
        pending.clear()

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_docs is not None and i >= max_docs:
                break
            pending.append(json.loads(line))
            if len(pending) >= batch:
                flush()
    if pending:
        flush()
    return np.concatenate(chunks)


def build_token_stream_wikitext(path: str, tokenizer: TokenizerWrapper, max_lines: int | None = None,
                                batch: int = 1024) -> np.ndarray:
    """Tokenize wikitext-style text (paragraph per line, ' = Title = ' headings). Lines keep
    their newline, and a new article (top-level heading) gets </s> <s> around it."""
    import re

    title = re.compile(r"^ = [^=].* = \n$")
    chunks: list[np.ndarray] = [np.asarray([tokenizer.bos_id], dtype=np.int32)]
    pending: list[str] = []

    def flush():
        for line, enc in zip(pending, tokenizer.raw.encode_batch(pending)):
            if title.match(line) and len(chunks) > 1:
                chunks.append(np.asarray([tokenizer.eos_id, tokenizer.bos_id], dtype=np.int32))
            chunks.append(np.asarray(enc.ids, dtype=np.int32))
        pending.clear()

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_lines is not None and i >= max_lines:
                break
            pending.append(line)
            if len(pending) >= batch:
                flush()
    if pending:
        flush()
    chunks.append(np.asarray([tokenizer.eos_id], dtype=np.int32))
    return np.concatenate(chunks)


class TokenWindowDataset(Dataset):
    def __init__(self, stream: np.ndarray, block_size: int, num_samples: int, seed: int = 0):
        if len(stream) <= block_size:
            raise ValueError(f"Token stream too short ({len(stream)}) for block_size={block_size}")
        self.stream = stream
        self.block_size = block_size
        self.num_samples = num_samples
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        # Deterministic per-index window start so runs are reproducible.
        rng = np.random.default_rng(self.seed + i)
        start = int(rng.integers(0, len(self.stream) - self.block_size))
        chunk = self.stream[start : start + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        # Labels are the unshifted inputs: the model shifts them internally
        # (shift_logits = logits[..., :-1], shift_labels = labels[..., 1:]).
        return {"input_ids": x, "labels": x.clone()}
