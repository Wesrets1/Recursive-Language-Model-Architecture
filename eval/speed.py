"""Phase 2: tokens/sec benchmark on a given device.

Compares:
  - fine-only greedy decoding (baseline), tokens/sec
  - coarse-draft + fine-verify cycles using the greedy acceptance rule, tokens/sec

Usage:
    python eval\\speed.py --device cpu --new-tokens 32
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from eval.acceptance import greedy_generate, score_draft  # noqa: E402
from expansion import expand_ids, load_expansion_table  # noqa: E402
from shared import TokenizerWrapper, get_device, save_json, set_seed  # noqa: E402


@torch.no_grad()
def fine_only_generate(fine_model, ctx_fine: list[int], new_tokens: int, eos_id: int, block: int):
    ids = list(ctx_fine)
    t0 = time.perf_counter()
    produced = 0
    for _ in range(new_tokens):
        seq = torch.tensor([ids[-block:]], dtype=torch.long, device=next(fine_model.parameters()).device)
        nxt = int(fine_model(input_ids=seq).logits[0, -1].argmax().item())
        ids.append(nxt)
        produced += 1
        if nxt == eos_id:
            break
    return produced, time.perf_counter() - t0


@torch.no_grad()
def hypothesized_generate(fine_model, coarse_model, ctx_fine, ctx_coarse, k, new_tokens, eos_fine, eos_coarse, table, block_f, block_c):
    fine_ids = list(ctx_fine)
    coarse_ids = list(ctx_coarse)
    produced = 0
    cycles = 0
    t0 = time.perf_counter()
    while produced < new_tokens:
        c_ctx = coarse_ids[-(block_c - k - 1):]
        draft_c = greedy_generate(coarse_model, torch.tensor([c_ctx], device=next(coarse_model.parameters()).device), k, eos_coarse)
        if eos_coarse in draft_c:
            draft_c = draft_c[: draft_c.index(eos_coarse)]
        if not draft_c:
            break
        draft_f = expand_ids(draft_c, table)
        if len(draft_f) >= block_f:
            draft_f = draft_f[: block_f - 1]
        preds = score_draft(fine_model, fine_ids, draft_f, block_f)
        matched = 0
        for j in range(len(draft_f)):
            if preds[j] == draft_f[j]:
                matched += 1
            else:
                break
        correction = preds[matched] if matched < len(preds) else None
        take = draft_f[:matched]
        if correction is not None:
            take.append(correction)
        fine_ids.extend(take)
        produced += len(take)
        coarse_ids.extend(draft_c)  # coarse context keeps the drafted tokens (simple boundary handling)
        cycles += 1
    return produced, cycles, time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fine-checkpoint", default="checkpoints/fine")
    p.add_argument("--coarse-checkpoint", default="checkpoints/coarse")
    p.add_argument("--expansion-table", default="tokenizers/coarse_expansions.json")
    p.add_argument("--val-file", default="data/tinystories_val.txt")
    p.add_argument("--draft-length", type=int, default=4)
    p.add_argument("--new-tokens", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--output", default="results/speed.json")
    args = p.parse_args()

    from transformers import LlamaForCausalLM

    set_seed(args.seed)
    device = get_device(args.device)
    fine_model = LlamaForCausalLM.from_pretrained(args.fine_checkpoint).to(device).eval()
    coarse_model = LlamaForCausalLM.from_pretrained(args.coarse_checkpoint).to(device).eval()
    tok_fine = TokenizerWrapper(str(Path(args.fine_checkpoint) / "tokenizer.json"))
    tok_coarse = TokenizerWrapper(str(Path(args.coarse_checkpoint) / "tokenizer.json"))
    table = load_expansion_table(args.expansion_table)
    block_f = fine_model.config.max_position_embeddings
    block_c = coarse_model.config.max_position_embeddings

    with open(args.val_file, "r", encoding="utf-8") as f:
        prompt = f.readline().strip()[:120]

    ctx_f = [tok_fine.bos_id] + tok_fine.encode(prompt)
    ctx_c = [tok_coarse.bos_id] + tok_coarse.encode(prompt)

    # Warmup
    fine_only_generate(fine_model, ctx_f, 2, tok_fine.eos_id, block_f)

    n_fine, t_fine = fine_only_generate(fine_model, ctx_f, args.new_tokens, tok_fine.eos_id, block_f)
    n_hyp, cycles, t_hyp = hypothesized_generate(
        fine_model, coarse_model, ctx_f, ctx_c, args.draft_length, args.new_tokens,
        tok_fine.eos_id, tok_coarse.eos_id, table, block_f, block_c,
    )

    out = {
        "device": str(device),
        "draft_length": args.draft_length,
        "fine_only_tokens_per_sec": round(n_fine / t_fine, 2),
        "fine_only_tokens": n_fine,
        "fine_only_seconds": round(t_fine, 3),
        "hypothesis_tokens_per_sec": round(n_hyp / t_hyp, 2),
        "hypothesis_tokens": n_hyp,
        "hypothesis_cycles": cycles,
        "hypothesis_seconds": round(t_hyp, 3),
        "speedup": round((n_hyp / t_hyp) / max(1e-9, n_fine / t_fine), 3),
    }
    print(out)
    save_json(out, args.output)


if __name__ == "__main__":
    main()
