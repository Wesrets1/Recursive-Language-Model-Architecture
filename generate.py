"""Sample text from an RLM-1 or RLM-2 checkpoint.

RLM-1/RLM-2 are pair-bound: position t predicts token t+2, so the next token
after a prefix of length n is read from logits at position n-2. The sequence
must be even-length, so an odd prefix is padded with one <pad> token.

RLM-2 checkpoints with MTP heads support speculative decoding: the MTP heads
draft the next tokens from the same forward pass and the main model verifies
them in one pass.

    python generate.py --checkpoint checkpoints/rlm2-20m-mtp --prompt "The capital of France is" --speculative
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import torch

sys.path.append(".")
from model.rlm import build_rlm  # noqa: E402
from model.rlm2 import build_rlm2  # noqa: E402
from shared import TokenizerWrapper, get_device  # noqa: E402


def load_model(ckpt: str, device: torch.device):
    ckpt = Path(ckpt)
    tok = TokenizerWrapper(str(ckpt / "tokenizer.json"))
    cfg = json.loads((ckpt / "config.json").read_text())
    if "attention_type" in cfg:
        keys = ["d_model", "n_head", "n_kv_head", "core_layers", "mlp_width", "embed_dim",
                "lite_dim", "lite_mlp", "conv_kernel", "block_size", "loss_offset", "ce_chunk",
                "attention_type", "window", "mtp_heads", "mtp_weight", "kv_rank", "q_rank",
                "rope_dim", "linear_chunk"]
        arch = {k: cfg[k] for k in keys if k in cfg}
        model = build_rlm2(tok.vocab_size, **arch).to(device)
    else:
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


def _autocast(device):
    if device.type in ("xpu", "cuda"):
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _probs(logits, temperature, top_k, top_p):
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
    return probs


def _sample(logits, temperature, top_k, top_p, g):
    if temperature <= 0:
        return int(logits.argmax())
    return int(torch.multinomial(_probs(logits, temperature, top_k, top_p), 1, generator=g))


@torch.no_grad()
def _forward(model, ids, pad_id, device):
    seq = list(ids)
    if len(seq) % 2:
        seq.append(pad_id)
    x = torch.tensor([seq], dtype=torch.long, device=device)
    with _autocast(device):
        out = model(x)
    return out.logits[0].float().cpu(), out.hidden_states[0].float().cpu()


@torch.no_grad()
def generate(model, tok, prompt: str, max_new: int = 64, temperature: float = 0.8,
             top_k: int = 40, top_p: float = 0.95, seed: int = 0, device=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = [tok.bos_id] + tok.encode(prompt)
    out_ids = list(ids)
    for _ in range(max_new):
        logits, _ = _forward(model, out_ids, tok.pad_id, device)
        nxt = _sample(logits[len(out_ids) - 2], temperature, top_k, top_p, g)
        out_ids.append(nxt)
        if nxt == tok.eos_id:
            break
    return tok.decode(out_ids)


@torch.no_grad()
def generate_speculative(model, tok, prompt: str, max_new: int = 64, temperature: float = 0.8,
                         top_k: int = 40, top_p: float = 0.95, seed: int = 0, device=None):
    """MTP speculative decoding. Returns (text, stats)."""
    mtp_heads = getattr(model, "mtp_heads", 0)
    if mtp_heads == 0:
        return generate(model, tok, prompt, max_new, temperature, top_k, top_p, seed, device), {}
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = [tok.bos_id] + tok.encode(prompt)
    out_ids = list(ids)
    stats = {"steps": 0, "drafted": 0, "accepted": 0, "bonus": 0}
    while len(out_ids) - len(ids) < max_new:
        n = len(out_ids)
        logits, hidden = _forward(model, out_ids, tok.pad_id, device)
        t = n - 2
        d0 = _sample(logits[t], temperature, top_k, top_p, g)
        drafts = [d0]
        qs = []
        for k in range(mtp_heads):
            hk = model.mtp_heads_list[k](hidden[t].to(device)).float()
            logits_k = model.lm_head(hk).float().cpu()
            if temperature <= 0:
                dk = int(logits_k.argmax())
                qs.append(None)
            else:
                qk = _probs(logits_k, temperature, top_k, top_p)
                dk = int(torch.multinomial(qk, 1, generator=g))
                qs.append(qk)
            drafts.append(dk)
        v_logits, _ = _forward(model, out_ids + drafts, tok.pad_id, device)
        accepted = [d0]
        rejected = False
        for i in range(1, len(drafts)):
            p_logits = v_logits[n - 2 + i]
            if temperature <= 0:
                p_tok = int(p_logits.argmax())
                if p_tok == drafts[i]:
                    accepted.append(drafts[i])
                else:
                    accepted.append(p_tok)
                    rejected = True
                    break
            else:
                p = _probs(p_logits, temperature, top_k, top_p)
                q = qs[i - 1]
                x_tok = drafts[i]
                ratio = (p[x_tok] / q[x_tok]).item() if q[x_tok] > 0 else float("inf")
                if torch.rand(1, generator=g).item() < min(1.0, ratio):
                    accepted.append(x_tok)
                else:
                    residual = torch.clamp(p - q, min=0.0)
                    if residual.sum() <= 0:
                        residual = p
                    residual = residual / residual.sum()
                    accepted.append(int(torch.multinomial(residual, 1, generator=g)))
                    rejected = True
                    break
        if not rejected:
            bonus_logits = v_logits[n - 2 + len(drafts)]
            accepted.append(_sample(bonus_logits, temperature, top_k, top_p, g))
            stats["bonus"] += 1
        stats["steps"] += 1
        stats["drafted"] += len(drafts)
        stats["accepted"] += len(accepted) - 1
        for tok_id in accepted:
            out_ids.append(tok_id)
            if tok_id == tok.eos_id:
                break
        if out_ids[-1] == tok.eos_id:
            break
    out_ids = out_ids[:len(ids) + max_new]
    return tok.decode(out_ids), stats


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
    ap.add_argument("--speculative", action="store_true", help="use MTP speculative decoding (RLM-2 with MTP heads)")
    a = ap.parse_args()
    device = get_device(a.device)
    model, tok = load_model(a.checkpoint, device)
    print(f"checkpoint {a.checkpoint}  device {device}")
    if a.speculative:
        text, stats = generate_speculative(model, tok, a.prompt, a.max_new, a.temperature, a.top_k, a.top_p, a.seed, device)
        print(text)
        if stats:
            print(f"speculative stats: {stats}")
    else:
        print(generate(model, tok, a.prompt, a.max_new, a.temperature, a.top_k, a.top_p, a.seed, device))


if __name__ == "__main__":
    main()
