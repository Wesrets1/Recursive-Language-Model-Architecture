"""Create a reasoning-token tokenizer: the 32k tokenizer plus <think> and </think>.

The base tokenizer is left untouched so existing checkpoints keep matching it.
New token ids are appended (32768 = <think>, 32769 = </think>), so every old
token keeps its id and old tokenized caches remain valid.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from tokenizers import Tokenizer

REASON_TOKENS = ["<think>", "</think>"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="tokenizers/rlm32k/tokenizer.json")
    ap.add_argument("--out", default="tokenizers/rlm32k-reason/tokenizer.json")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.base)
    before = tok.get_vocab_size()
    added = tok.add_special_tokens(REASON_TOKENS)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tok.save(a.out)
    print(f"vocab {before} -> {tok.get_vocab_size()} (added {added})")
    for s in REASON_TOKENS:
        print(s, tok.token_to_id(s))
    ids = tok.encode("Problem: 1+1\n<think>\n1+1=2\n</think>\nAnswer: 2").ids
    print("roundtrip:", repr(tok.decode(ids, skip_special_tokens=False)))


if __name__ == "__main__":
    main()
