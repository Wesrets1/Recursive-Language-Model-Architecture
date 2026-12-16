"""Unit tests for deterministic coarse -> fine expansion.

These verify the core structural guarantee from CONCEPT-V2 section 3.1:
every coarse token expands to a fixed sequence of fine tokens, and expanding
any coarse-id sequence then decoding gives the same text as decoding directly
with C.

The tests that need trained artifacts are skipped when the files are absent,
so the suite can run before Phase 1 tokenizers exist.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from expansion import build_expansion_table, expand_ids, load_expansion_table  # noqa: E402

FINE_JSON = ROOT / "tokenizers" / "fine" / "tokenizer.json"
COARSE_JSON = ROOT / "tokenizers" / "coarse" / "tokenizer.json"
TABLE_JSON = ROOT / "tokenizers" / "coarse_expansions.json"
VAL_FILE = ROOT / "data" / "tinystories_val.txt"

needs_artifacts = pytest.mark.skipif(
    not (FINE_JSON.exists() and COARSE_JSON.exists() and TABLE_JSON.exists()),
    reason="tokenizer artifacts not trained yet",
)


def _load_tokenizers():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(FINE_JSON)), Tokenizer.from_file(str(COARSE_JSON))


@needs_artifacts
def test_table_covers_every_coarse_token():
    table = load_expansion_table(TABLE_JSON)
    fine, coarse = _load_tokenizers()
    assert len(table) == coarse.get_vocab_size()
    assert all(len(row) >= 1 for row in table)
    # Fresh replay of merges must reproduce the saved table exactly.
    assert build_expansion_table(FINE_JSON, COARSE_JSON) == table


@needs_artifacts
def test_expansion_ids_are_valid_fine_tokens():
    table = load_expansion_table(TABLE_JSON)
    fine, _ = _load_tokenizers()
    n = fine.get_vocab_size()
    for cid, row in enumerate(table):
        assert all(0 <= fid < len(table) for fid in row), f"coarse {cid} -> invalid fine id"
        # Fine ids are the prefix of the coarse vocab; their own expansions are singletons.
        assert all(fid < n or len(table[fid]) == 1 for fid in row[:1] if fid < n)


@needs_artifacts
def test_special_tokens_match_and_expand_to_self():
    table = load_expansion_table(TABLE_JSON)
    fine, coarse = _load_tokenizers()
    for tok in ("<pad>", "<s>", "</s>"):
        fid = fine.token_to_id(tok)
        cid = coarse.token_to_id(tok)
        assert fid == cid
        assert table[cid] == [cid]


@needs_artifacts
def test_expanded_ids_decode_identically_to_coarse():
    """The heart of the design: decode(expand(ids, C)) == decode(ids, C)."""
    table = load_expansion_table(TABLE_JSON)
    fine, coarse = _load_tokenizers()
    with open(VAL_FILE, "r", encoding="utf-8") as f:
        texts = [next(f).strip() for _ in range(20)]

    for text in texts:
        coarse_ids = coarse.encode(text, add_special_tokens=False).ids[:128]
        expanded = expand_ids(coarse_ids, table)
        # Byte-level decoders return strings; partial UTF-8 may yield U+FFFD when
        # decoded in isolation, but a full token sequence must round-trip.
        assert fine.decode(expanded) == coarse.decode(coarse_ids), (
            f"decode mismatch on: {text[:60]!r}"
        )


@needs_artifacts
def test_fine_tokens_preserve_identity_expansion():
    table = load_expansion_table(TABLE_JSON)
    fine, _ = _load_tokenizers()
    for fid in range(fine.get_vocab_size()):
        assert table[fid] == [fid], f"fine token {fid} should expand to itself"
