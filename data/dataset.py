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
        y = torch.from_numpy(chunk[1:])
        return {"input_ids": x, "labels": y}
