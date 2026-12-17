"""How does the adaptive model spend its loops? Distribution, by source, and vs token difficulty."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import LlamaConfig

sys.path.append(".")
from model.rlm import RLMModel
from shared import TokenizerWrapper, get_device

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="checkpoints/rlm-1")
p.add_argument("--windows", type=int, default=48)
p.add_argument("--block", type=int, default=1024)
a = p.parse_args()

device = get_device("auto")
tok = TokenizerWrapper("tokenizers/medium64k/tokenizer.json")
cfg = LlamaConfig(**json.load(open(Path(a.ckpt) / "config.json")))
model = RLMModel(cfg).to(device).eval()
model.load_state_dict(torch.load(Path(a.ckpt) / "pytorch_model.bin", map_location=device))
digit_ids = np.array([i for i in range(tok.vocab_size) if tok.decode([i], skip_special_tokens=False).strip().isdigit()])
print(f"checkpoint {a.ckpt}, max loops {model.num_loops}, min loops {model.halt_min_loops}")

sources = {"wikipedia": "data/wikitext_val.medium64k.all.npy",
           "fineweb-edu": "data/fineweb_edu_val.medium64k.all.npy",
           "math": "data/math_val.medium64k.all.npy"}
rng = np.random.default_rng(0)
allL, allLoss, allDigit = [], [], []
for name, path in sources.items():
    s = np.load(path, mmap_mode="r")
    L, S, D = [], [], []
    for _ in range(a.windows):
        st = int(rng.integers(0, len(s) - a.block - 1))
        x = torch.from_numpy(np.asarray(s[st:st + a.block + 1], dtype=np.int64)).to(device)
        ids = x[:-1][None]
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            out = model(input_ids=ids)
        target = x[1:a.block]  # the token each position is trying to predict
        loss = F.cross_entropy(out.logits[0, :-1].float(), target, reduction="none")
        L.append(out.n_updates[0, :-1].cpu().numpy()); S.append(loss.cpu().numpy())
        D.append(np.isin(target.cpu().numpy(), digit_ids))
    L, S, D = map(np.concatenate, (L, S, D))
    allL.append(L); allLoss.append(S); allDigit.append(D)
    print(f"\n== {name}  ({len(L):,} tokens)")
    print(f"  loops: mean {L.mean():.2f} | median {np.median(L):.0f} | p90 {np.percentile(L, 90):.0f} | p99 {np.percentile(L, 99):.0f} | max {L.max():.0f}")
    print(f"  share of tokens with >=4 loops {np.mean(L >= 4):.1%} | >=8 {np.mean(L >= 8):.1%} | >=16 {np.mean(L >= 16):.1%} | 24: {np.mean(L >= 24):.1%}")
    hard = S >= np.percentile(S, 90)
    easy = S <= np.percentile(S, 50)
    print(f"  loops on hardest 10% of tokens {L[hard].mean():.2f} vs easiest 50% {L[easy].mean():.2f}   (loss {S[hard].mean():.2f} vs {S[easy].mean():.2f})")
    if D.any():
        print(f"  loops when the next token is a digit {L[D].mean():.2f} vs other {L[~D].mean():.2f}")

L, S = np.concatenate(allL), np.concatenate(allLoss)
rank = lambda v: np.argsort(np.argsort(v)).astype(float)
print(f"\nSpearman correlation between loops and token loss (all sources): {np.corrcoef(rank(L), rank(S))[0, 1]:+.3f}")
print("loop histogram (all):", {int(k): f"{(L == k).mean():.1%}" for k in np.unique(L) if (L == k).mean() >= 0.005})
