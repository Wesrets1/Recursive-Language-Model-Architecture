"""Phase 1 gate: greedy acceptance rate of coarse drafts verified by the fine model.

For each prompt:
  1. Coarse model drafts k coarse tokens greedily (its context is C-tokenized).
  2. The draft is expanded deterministically into fine tokens via the merge table.
  3. The fine model scores context + expanded draft in ONE parallel forward pass.
  4. We count the longest prefix of draft fine tokens that matches the fine
     model's greedy top-1 prediction, plus one corrected token after the first
     mismatch (speculative greedy acceptance).

Reports mean accepted fine tokens per cycle, acceptance by draft position, and
accepted fine tokens per verified forward pass (tokens per fine call).

Usage:
    python eval\\acceptance.py --fine-checkpoint checkpoints\\fine \
        --coarse-checkpoint checkpoints\\coarse --draft-lengths 1 2 4 8 --num-prompts 50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from expansion import expand_ids, load_expansion_table  # noqa: E402
from shared import TokenizerWrapper, get_device, save_json, set_seed  # noqa: E402


@torch.no_grad()
def greedy_generate(model, input_ids: torch.Tensor, max_new_tokens: int, eos_id: int, level: int = None) -> list[int]:
    """Greedy decoding without KV cache (tiny models; straightforward to verify)."""
    model.eval()
    ids = input_ids.clone()
    out: list[int] = []
    for _ in range(max_new_tokens):
        if level is not None:
            logits = model(input_ids=ids, level=level).logits[0, -1]
        else:
            logits = model(input_ids=ids).logits[0, -1]
        nxt = int(torch.argmax(logits).item())
        out.append(nxt)
        if nxt == eos_id:
            break
        ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
    return out


@torch.no_grad()
def score_draft(fine_model, context_fine: list[int], draft_fine: list[int], block_size: int, level: int = None) -> list[int]:
    """Return fine model's greedy next-token prediction at each draft position."""
    # Keep as much context as fits alongside the draft inside the model window.
    max_ctx = block_size - len(draft_fine) - 1
    if max_ctx < 1:
        raise ValueError("Draft longer than model context")
    ctx = context_fine[-max_ctx:]
    seq = torch.tensor([ctx + draft_fine], dtype=torch.long, device=next(fine_model.parameters()).device)
    if level is not None:
        logits = fine_model(input_ids=seq, level=level).logits[0]
    else:
        logits = fine_model(input_ids=seq).logits[0]
    # Position len(ctx)-1+j predicts draft token j.
    start = len(ctx) - 1
    preds = logits[start : start + len(draft_fine)].argmax(dim=-1)
    return preds.tolist()


def evaluate(args: argparse.Namespace) -> dict:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from model.twin_model import TwinLlamaModel
    from transformers import LlamaForCausalLM, LlamaConfig

    set_seed(args.seed)
    device = get_device(args.device)

    # Detect twin model checkpoint (has pytorch_model.bin + config.json + tokenizer_fine/coarse.json)
    fine_ckpt = Path(args.fine_checkpoint)
    coarse_ckpt = Path(args.coarse_checkpoint)
    is_twin = (fine_ckpt == coarse_ckpt) and (fine_ckpt / "pytorch_model.bin").exists()

    if is_twin:
        # Load twin model
        config = LlamaConfig.from_pretrained(fine_ckpt)
        twin_model = TwinLlamaModel(config).to(device).eval()
        state_dict = torch.load(fine_ckpt / "pytorch_model.bin", map_location=device)
        twin_model.load_state_dict(state_dict)
        fine_model = twin_model
        coarse_model = twin_model
        tok_fine = TokenizerWrapper(str(fine_ckpt / "tokenizer_fine.json"))
        tok_coarse = TokenizerWrapper(str(fine_ckpt / "tokenizer_coarse.json"))
    else:
        # Separate models
        fine_model = LlamaForCausalLM.from_pretrained(fine_ckpt).to(device).eval()
        coarse_model = LlamaForCausalLM.from_pretrained(coarse_ckpt).to(device).eval()
        tok_fine = TokenizerWrapper(str(fine_ckpt / "tokenizer.json"))
        tok_coarse = TokenizerWrapper(str(coarse_ckpt / "tokenizer.json"))

    table = load_expansion_table(args.expansion_table)

    block_fine = fine_model.config.max_position_embeddings
    block_coarse = coarse_model.config.max_position_embeddings

    # Prompts: prefixes of held-out stories.
    prompts: list[str] = []
    with open(args.val_file, "r", encoding="utf-8") as f:
        for line in f:
            story = line.strip()
            if len(story) < 80:
                continue
            prompts.append(story[: args.prompt_chars])
            if len(prompts) >= args.num_prompts:
                break
    if not prompts:
        raise RuntimeError("No prompts found")

    results: dict[int, dict] = {}
    for k in args.draft_lengths:
        accepted_per_cycle: list[int] = []
        pos_counts: list[int] = []
        pos_hits: list[int] = []
        total_draft_fine = 0
        total_accepted = 0
        total_cycles = 0

        for prompt in prompts:
            fine_ctx = [tok_fine.bos_id] + tok_fine.encode(prompt)
            coarse_ctx = [tok_coarse.bos_id] + tok_coarse.encode(prompt)
            # Fit coarse prompt inside the coarse window with room for k draft tokens.
            coarse_ctx = coarse_ctx[-(block_coarse - k - 1):]
            coarse_in = torch.tensor([coarse_ctx], dtype=torch.long, device=device)

            draft_coarse_ids = greedy_generate(coarse_model, coarse_in, k, tok_coarse.eos_id, level=1 if is_twin else None)
            # Drop trailing EOS from the drafted text (it may not be expanded as text).
            if tok_coarse.eos_id in draft_coarse_ids:
                draft_coarse_ids = draft_coarse_ids[: draft_coarse_ids.index(tok_coarse.eos_id)]
            if not draft_coarse_ids:
                accepted_per_cycle.append(0)
                continue

            draft_fine = expand_ids(draft_coarse_ids, table)
            if len(draft_fine) >= block_fine:
                draft_fine = draft_fine[: block_fine - 1]

            preds = score_draft(fine_model, fine_ctx, draft_fine, block_fine, level=0 if is_twin else None)

            matched = 0
            for j in range(len(draft_fine)):
                hit = int(preds[j] == draft_fine[j])
                if hit:
                    matched += 1
                else:
                    break
            # Greedy speculative acceptance: accepted prefix + one corrected token.
            accepted = matched + 1
            accepted_per_cycle.append(accepted)
            total_accepted += accepted
            total_cycles += 1
            total_draft_fine += len(draft_fine)
            while len(pos_hits) < len(draft_fine):
                pos_hits.append(0)
                pos_counts.append(0)
            for j in range(len(draft_fine)):
                pos_counts[j] += 1
                if j < matched:
                    pos_hits[j] += 1

        mean_acc = sum(accepted_per_cycle) / max(1, len(accepted_per_cycle))
        std_acc = (
            sum((x - mean_acc) ** 2 for x in accepted_per_cycle) / max(1, len(accepted_per_cycle))
        ) ** 0.5
        by_pos = [
            round(pos_hits[j] / pos_counts[j], 4) if pos_counts[j] else 0.0
            for j in range(len(pos_counts))
        ]
        results[k] = {
            "draft_coarse_tokens": k,
            "num_prompts": len(prompts),
            "mean_accepted_fine_tokens_per_cycle": round(mean_acc, 3),
            "std_accepted_fine_tokens_per_cycle": round(std_acc, 3),
            "mean_draft_fine_tokens": round(total_draft_fine / max(1, total_cycles), 2),
            "total_cycles": total_cycles,
            "total_accepted_fine_tokens": total_accepted,
            "acceptance_by_fine_position": by_pos,
        }
        print(
            f"k={k:2d} coarse -> draft {results[k]['mean_draft_fine_tokens']:.1f} fine tokens | "
            f"accepted/cycle {mean_acc:.2f} +/- {std_acc:.2f} | by position {by_pos[:12]}"
        )

    out = {
        "fine_checkpoint": args.fine_checkpoint,
        "coarse_checkpoint": args.coarse_checkpoint,
        "draft_lengths": args.draft_lengths,
        "results": {str(k): v for k, v in results.items()},
    }
    save_json(out, args.output)
    print(f"wrote {args.output}")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fine-checkpoint", default="checkpoints/fine")
    p.add_argument("--coarse-checkpoint", default="checkpoints/coarse")
    p.add_argument("--expansion-table", default="tokenizers/coarse_expansions.json")
    p.add_argument("--val-file", default="data/tinystories_val.txt")
    p.add_argument("--num-prompts", type=int, default=50)
    p.add_argument("--prompt-chars", type=int, default=120)
    p.add_argument("--draft-lengths", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--output", default="results/acceptance.json")
    args = p.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
