"""Sample text from an RLM-1 checkpoint.

RLM-1 is pair-bound: position t predicts token t+2, so the next token after a
prefix of length n is read from logits at position n-2. The sequence must be
even-length, so an odd prefix is padded with one <pad> token.

    python generate.py --checkpoint checkpoints/rlm-1 --prompt "The capital of France is" --max-new 64
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(".")
from model.rlm import build_rlm  # noqa: E402
from shared import TokenizerWrapper, get_device  # noqa: E402


def load_model(ckpt: str, device: torch.device):
    ckpt = Path(ckpt)
    tok = TokenizerWrapper(str(ckpt / "tokenizer.json"))
    import json
    cfg = json.loads((ckpt / "config.json").read_text())
    arch = dict(
        d_model=cfg["d_model"], n_head=cfg["n_head"], n_kv_head=cfg["n_kv_head"],
        core_layers=cfg["core_layers"], num_loops=cfg["num_loops"], mlp_width=cfg["mlp_width"],
        embed_dim=cfg["embed_dim"], lite_dim=cfg["lite_dim"], lite_mlp=cfg["lite_mlp"],
        conv_kernel=cfg["conv_kernel"], bigram_buckets=cfg["bigram_buckets"],
        two_level=cfg["two_level"], block_size=cfg["block_size"], bptt_loops=cfg["bptt_loops"],
        recurrence=cfg["recurrence"],
    )
    if "a_init" in cfg:
        arch["a_init"] = cfg["a_init"]
    model = build_rlm(tok.vocab_size, **arch).to(device)
    sd = torch.load(ckpt / "pytorch_model.bin", map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    model.eval()
    return model, tok


@torch.no_grad()
def generate(model, tok, prompt: str, max_new: int = 64, temperature: float = 0.8,
             top_k: int = 40, top_p: float = 0.95, seed: int = 0, device=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = [tok.bos_id] + tok.encode(prompt)
    out_ids = list(ids)
    for _ in range(max_new):
        seq = list(out_ids)
        if len(seq) % 2:
            seq.append(tok.pad_id)
        x = torch.tensor([seq], dtype=torch.long, device=device)
        logits = model(x).logits[0, len(out_ids) - 2].float().cpu()
        if temperature <= 0:
            nxt = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[-1]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                keep = cum - sorted_probs < top_p
                probs = torch.zeros_like(probs)
                probs[sorted_idx[keep]] = sorted_probs[keep]
                probs = probs / probs.sum()
            nxt = int(torch.multinomial(probs, 1, generator=g))
        out_ids.append(nxt)
        if nxt == tok.eos_id:
            break
    return tok.decode(out_ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/rlm-1")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = get_device(a.device)
    model, tok = load_model(a.checkpoint, device)
    print(f"checkpoint {a.checkpoint}  device {device}")
    print(generate(model, tok, a.prompt, a.max_new, a.temperature, a.top_k, a.top_p, a.seed, device))


if __name__ == "__main__":
    main()
