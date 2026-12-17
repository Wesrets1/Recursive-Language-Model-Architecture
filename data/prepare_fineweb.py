"""Download more FineWeb-Edu documents as JSONL (one document per line)."""
import json, sys
from pathlib import Path
from datasets import load_dataset

n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
n_val = 1000
ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
out = Path("data")
with open(out / "fineweb_edu_train.jsonl", "w", encoding="utf-8") as tr, open(out / "fineweb_edu_val.jsonl", "w", encoding="utf-8") as va:
    for i, ex in enumerate(ds):
        text = ex["text"].strip()
        if not text:
            continue
        (va if i < n_val else tr).write(json.dumps(text) + "\n")
        if i >= n_val + n_train:
            break
        if i % 20000 == 0:
            print(i, flush=True)
print("done")
