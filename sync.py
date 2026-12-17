"""Push/pull RLM-1 checkpoints and tokenized data to a Hugging Face Hub repo.

    python sync.py push --repo Wesrets/rlm-1-checkpoints --dir checkpoints/rlm-1
    python sync.py pull --repo Wesrets/rlm-1-checkpoints --dir checkpoints/rlm-1
    python sync.py pull-data --repo Wesrets/rlm-1-checkpoints --data-dir data

Uses the huggingface_hub library; set HF_TOKEN in the environment (or `huggingface-cli login`).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

DATA_FILES = [
    "fineweb_edu_train.rlm32k.all.npy", "fineweb_edu_val.rlm32k.all.npy",
    "wikitext_train_clean.rlm32k.all.npy", "wikitext_val_clean.rlm32k.all.npy",
    "math_train.rlm32k.all.npy", "math_val.rlm32k.all.npy",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull", "pull-data"])
    ap.add_argument("--repo", required=True, help="e.g. wesrets1/rlm-1-checkpoints")
    ap.add_argument("--dir", default="checkpoints/rlm-1")
    ap.add_argument("--data-dir", default="data")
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
    elif a.action == "pull":
        Path(a.dir).mkdir(parents=True, exist_ok=True)
        for name in a.files:
            try:
                p = hf_hub_download(a.repo, name, repo_type="model")
                Path(a.dir, name).write_bytes(Path(p).read_bytes())
                print("pulled", name)
            except Exception as e:
                print("skip", name, str(e)[:80])
    else:
        Path(a.data_dir).mkdir(parents=True, exist_ok=True)
        for name in DATA_FILES:
            dst = Path(a.data_dir) / name
            if dst.exists():
                print("have", name)
                continue
            p = hf_hub_download(a.repo, f"data/{name}", repo_type="model")
            dst.write_bytes(Path(p).read_bytes())
            print("pulled", name)


if __name__ == "__main__":
    main()
