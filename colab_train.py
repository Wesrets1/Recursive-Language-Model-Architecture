"""Colab TPU (v5e-1) training cell: pull checkpoint + data, train in BF16 on XLA, push back.

In a Colab notebook with a TPU runtime:
    !pip install -q torch_xla[tpu] -f https://storage.googleapis.com/libtpu-releases/index.html
    !python colab_train.py --repo Wesrets/rlm-1-checkpoints --steps 2000 --device xla
"""
import argparse, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Wesrets/rlm-1-checkpoints")
ap.add_argument("--dir", default="checkpoints/rlm-1")
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--preset", default="rlm-1")
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--lr-muon", type=float, default=5e-3)
ap.add_argument("--save-every", type=int, default=100)
ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--device", default="auto", help="auto | xla (TPU) | cuda (T4) | cpu")
a = ap.parse_args()

# 1. pull the tokenized data caches and the latest checkpoint from Hugging Face
subprocess.run([sys.executable, "sync.py", "pull-data", "--repo", a.repo, "--data-dir", "data"], check=False)
subprocess.run([sys.executable, "sync.py", "pull", "--repo", a.repo, "--dir", a.dir], check=False)

# 2. train (resumes from the pulled checkpoint automatically; BF16 on TPU, FP16+GradScaler on T4)
cmd = [sys.executable, "train.py", "--preset", a.preset, "--corpus", "mix", "--steps", str(a.steps),
       "--batch-size", "1", "--accum", str(a.accum), "--lr", str(a.lr), "--lr-muon", str(a.lr_muon),
       "--warmup-steps", "200", "--decay-frac", "0.15", "--optimizer", "muon",
       "--save-every", str(a.save_every), "--eval-every", str(a.eval_every), "--keep", "3",
       "--out-dir", a.dir, "--run-name", "rlm-1-colab"]
if a.device != "auto":
    cmd += ["--device", a.device]
print("running:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

# 3. push the updated checkpoint back
subprocess.run([sys.executable, "sync.py", "push", "--repo", a.repo, "--dir", a.dir], check=True)
print("done: checkpoint pushed to", a.repo)
