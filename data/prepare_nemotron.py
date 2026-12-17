"""Download a slice of Nemotron-CC-v2.1 High-Quality bucket as JSONL."""
import json, sys
from pathlib import Path
from datasets import load_dataset

n_train = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
n_val = 1000
ds = load_dataset("nvidia/Nemotron-CC-v2.1", data_dir="High-Quality", split="train", streaming=True)
out = Path("data")
with open(out / "nemotron_hq_train.jsonl", "w", encoding="utf-8") as tr, open(out / "nemotron_hq_val.jsonl", "w", encoding="utf-8") as va:
    for i, ex in enumerate(ds):
        text = (ex.get("text") or "").strip()
        if not text:
            continue
        (va if i < n_val else tr).write(json.dumps(text) + "\n")
        if i >= n_val + n_train:
            break
        if i % 20000 == 0:
            print(i, flush=True)
print("done")
