"""Tokenize the cleaned mix with the 32k tokenizer into cached .npy streams."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.append(".")
from shared import TokenizerWrapper
from data.dataset import build_token_stream_jsonl, build_token_stream_wikitext

tok = TokenizerWrapper("tokenizers/rlm32k/tokenizer.json")
tag = "rlm32k"
jobs = [
    ("data/fineweb_edu_train.jsonl", "jsonl", None),
    ("data/fineweb_edu_val.jsonl", "jsonl", None),
    ("data/wikitext_train_clean.txt", "wikitext", None),
    ("data/wikitext_val_clean.txt", "wikitext", None),
    ("data/math_train.jsonl", "jsonl", None),
    ("data/math_val.jsonl", "jsonl", None),
]
for path, kind, limit in jobs:
    out = Path(path).with_suffix(f".{tag}.npy")
    if out.exists():
        print("cached", out.name, len(np.load(out, mmap_mode="r")), flush=True)
        continue
    t0 = time.time()
    if kind == "jsonl":
        s = build_token_stream_jsonl(path, tok, limit)
    else:
        s = build_token_stream_wikitext(path, tok, limit)
    np.save(out, s)
    print(out.name, len(s), "tokens", round(time.time() - t0, 1), "s", flush=True)
