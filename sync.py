"""Push/pull RLM-1 checkpoints to a Hugging Face Hub repo (or any git remote).

    python sync.py push --repo <user>/rlm-1-checkpoints --dir checkpoints/rlm-1
    python sync.py pull --repo <user>/rlm-1-checkpoints --dir checkpoints/rlm-1

Uses the huggingface_hub library; set HF_TOKEN in the environment (or `huggingface-cli login`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--repo", required=True, help="e.g. wesrets1/rlm-1-checkpoints")
    ap.add_argument("--dir", default="checkpoints/rlm-1")
    ap.add_argument("--files", nargs="*", default=["pytorch_model.bin", "config.json", "tokenizer.json", "train_state.pt"])
    a = ap.parse_args()
    api = HfApi()
    if a.action == "push":
        api.create_repo(a.repo, repo_type="model", exist_ok=True)
        for name in a.files:
            p = Path(a.dir) / name
            if p.exists():
                api.upload_file(path_or_fileobj=str(p), path_in_repo=name, repo_id=a.repo, repo_type="model")
                print("pushed", name)
    else:
        Path(a.dir).mkdir(parents=True, exist_ok=True)
        for name in a.files:
            try:
                p = hf_hub_download(a.repo, name, repo_type="model")
                Path(a.dir, name).write_bytes(Path(p).read_bytes())
                print("pulled", name)
            except Exception as e:
                print("skip", name, str(e)[:80])


if __name__ == "__main__":
    main()
