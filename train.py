"""Minimal causal-LM training loop for the fine or coarse model.

Usage:
    python train.py --kind fine   --steps 2000 --batch-size 32
    python train.py --kind coarse --steps 2000 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import TokenWindowDataset, build_token_stream
from model.models import build_coarse_model, build_fine_model, describe
from shared import Logger, TokenizerWrapper, get_device, print_runtime_info, save_json, set_seed


def _paths(kind: str, root: str = "tokenizers") -> tuple[Path, Path]:
    root = Path(root)
    if kind == "fine":
        return root / "fine" / "tokenizer.json", root / "fine" / "vocab.json"
    return root / "coarse" / "tokenizer.json", root / "coarse" / "vocab.json"


def train(args: argparse.Namespace) -> dict:
    device = get_device(args.device)
    print_runtime_info(device)
    set_seed(args.seed)

    tok_path, _ = _paths(args.kind, args.tokenizer_root)
    tokenizer = TokenizerWrapper(str(tok_path))
    print(f"tokenizer[{args.kind}] vocab={tokenizer.vocab_size}")

    data_file = args.train_file or "data/tinystories_train.txt"
    stream = build_token_stream(data_file, tokenizer, max_stories=args.max_stories)
    print(f"token stream length: {len(stream):,} tokens")

    dataset = TokenWindowDataset(stream, args.block_size, args.num_samples, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=True)

    if args.kind == "fine":
        model = build_fine_model(block_size=args.block_size, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    else:
        model = build_coarse_model(block_size=args.block_size, n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
    print(describe(model))
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    out_dir = Path(args.out_dir) / args.kind
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(Path(args.results_dir) / f"train_{args.kind}_seed{args.seed}.jsonl")
    save_json(
        {
            "kind": args.kind,
            "seed": args.seed,
            "device": str(device),
            "args": vars(args),
            "model": describe(model),
        },
        Path(args.results_dir) / f"train_{args.kind}_config.json",
    )

    # Mixed precision
    use_amp = device.type == "xpu" or device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    autocast_dtype = torch.bfloat16 if device.type == "xpu" else torch.float16

    model.train()
    step = 0
    running_loss = 0.0
    running_n = 0
    t0 = time.time()
    while step < args.steps:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss

            # Sanity check (CONCEPT-V2 section 0): untrained loss ~ ln(vocab_size).
            if step == 0:
                expected = math.log(tokenizer.vocab_size)
                print(f"initial loss={loss.item():.3f}, expected ln(vocab)={expected:.3f}")
                if abs(loss.item() - expected) > 1.0:
                    raise AssertionError(
                        f"Initial loss {loss.item():.3f} far from ln(vocab) {expected:.3f}"
                    )

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            lv = loss.item()
            running_loss += lv
            running_n += 1
            if step % args.log_every == 0:
                logger.log(step=step, loss=lv, grad_norm=float(grad_norm), elapsed=round(time.time() - t0, 2))
                print(f"step {step:5d} | loss {lv:.4f} | grad {float(grad_norm):.2f} | {time.time() - t0:.1f}s")
            step += 1
            if step >= args.steps:
                break

    model.eval()
    model.save_pretrained(out_dir)
    tokenizer.raw.save(str(out_dir / "tokenizer.json"))
    summary = {"kind": args.kind, "steps": step, "mean_train_loss": running_loss / max(1, running_n), "elapsed_s": round(time.time() - t0, 1)}
    print("done:", summary)
    save_json(summary, Path(args.results_dir) / f"train_{args.kind}_summary.json")
    logger.close()
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["fine", "coarse"], required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--num-samples", type=int, default=50_000)
    p.add_argument("--max-stories", type=int, default=None)
    p.add_argument("--train-file", default=None)
    p.add_argument("--tokenizer-root", default="tokenizers")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--log-every", type=int, default=25)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
