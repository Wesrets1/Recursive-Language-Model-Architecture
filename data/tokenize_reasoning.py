"""Tokenize the reasoning-token math corpus with the reasoning tokenizer.

Writes data/math_reason_train.rlm32k-reason.all.npy and the val cache.
The base 32k tokenizer ids are unchanged (new tokens are appended at 32768/32769),
so the existing fineweb/wikitext caches remain valid with this tokenizer.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.append(".")
from data.dataset import build_token_stream_jsonl  # noqa: E402
from shared import TokenizerWrapper  # noqa: E402

TOKENIZER = "tokenizers/rlm32k-reason/tokenizer.json"
TAG = "rlm32k-reason"


def main() -> None:
    tok = TokenizerWrapper(TOKENIZER)
    print("vocab", tok.vocab_size, "think", tok.raw.token_to_id("<think>"), "end", tok.raw.token_to_id("</think>"))
    for path in ("data/math_reason_train.jsonl", "data/math_reason_val.jsonl"):
        out = Path(path).with_suffix(f".{TAG}.all.npy")
        if out.exists():
            print("cached", out.name, len(np.load(out, mmap_mode="r")))
            continue
        t0 = time.time()
        stream = build_token_stream_jsonl(path, tok, None)
        np.save(out, stream)
        print(out.name, len(stream), "tokens", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
