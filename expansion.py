"""Deterministic coarse -> fine token expansion table.

The coarse tokenizer C is trained by continuing BPE merges from the fine
tokenizer F (same ByteLevel pre-tokenizer, same training corpus, same special
tokens). Because C's merge list is an extension of F's, every coarse token is
built from fine tokens by the remaining merges. We replay those merges
symbolically to obtain, for each coarse token id, the exact list of fine token
ids it expands to.

This is exact even for tokens that are partial UTF-8 byte sequences, which is
why we replay merges instead of decoding and re-encoding text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def _load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_merge(entry) -> tuple[str, str]:
    """tokenizers >= 0.20 stores merges as [a, b]; older versions as 'a b'."""
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        return entry[0], entry[1]
    if isinstance(entry, str):
        a, b = entry.split(" ", 1)
        return a, b
    raise ValueError(f"Unrecognized merge entry: {entry!r}")


def build_expansion_table(
    fine_tokenizer_path: str | Path,
    coarse_tokenizer_path: str | Path,
) -> list[list[int]]:
    """Return `table[cid] = [fid, ...]` for every coarse token id.

    Raises if C's vocabulary is not an extension of F's.
    """
    fine = _load_json(fine_tokenizer_path)
    coarse = _load_json(coarse_tokenizer_path)

    fine_vocab: dict[str, int] = fine["model"]["vocab"]
    coarse_vocab: dict[str, int] = coarse["model"]["vocab"]
    fine_merges = [_normalize_merge(m) for m in fine["model"]["merges"]]
    coarse_merges = [_normalize_merge(m) for m in coarse["model"]["merges"]]

    fine_size = len(fine_vocab)
    coarse_size = len(coarse_vocab)

    # F's tokens must keep identical ids in C's vocabulary.
    for tok, fid in fine_vocab.items():
        if coarse_vocab.get(tok) != fid:
            raise ValueError(
                f"Fine vocab token {tok!r} (id {fid}) is not preserved in coarse vocab"
            )

    if len(coarse_merges) < len(fine_merges):
        raise ValueError("Coarse tokenizer has fewer merges than fine tokenizer")
    if coarse_merges[: len(fine_merges)] != fine_merges:
        raise ValueError("Coarse merges do not start with the fine merges")

    # Ids 0..fine_size-1 (specials, base alphabet, F merge tokens) expand to themselves.
    table: list[list[int]] = [[i] for i in range(fine_size)]

    for a, b in coarse_merges[len(fine_merges):]:
        merged = a + b
        if merged not in coarse_vocab:
            raise ValueError(f"Merge produced unknown coarse token {merged!r}")
        cid = coarse_vocab[merged]
        if cid != len(table):
            raise ValueError(
                f"Expected new merge token id {len(table)}, got {cid} for {merged!r}"
            )
        a_id = coarse_vocab[a]
        b_id = coarse_vocab[b]
        if a_id >= cid or b_id >= cid:
            raise ValueError(f"Merge for {merged!r} references a later token")
        table.append(table[a_id] + table[b_id])

    if len(table) != coarse_size:
        raise ValueError(
            f"Expansion table covers {len(table)} coarse tokens, expected {coarse_size}"
        )
    return table


def save_expansion_table(table: list[list[int]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(table, f, separators=(",", ":"))


def load_expansion_table(path: str | Path) -> list[list[int]]:
    with open(path, "r", encoding="utf-8") as f:
        table = json.load(f)
    return [[int(x) for x in row] for row in table]


def expand_ids(coarse_ids: Iterable[int], table: list[list[int]]) -> list[int]:
    """Expand a sequence of coarse ids into fine ids."""
    out: list[int] = []
    for cid in coarse_ids:
        out.extend(table[int(cid)])
    return out
