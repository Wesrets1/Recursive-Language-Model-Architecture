"""Joint training of the twin model (shared body, coarse + fine heads).

Usage:
    python train_twin.py --device xpu --steps 5000 --batch-size 32 --n-embd 320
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
from model.twin_model import build_twin_model, count_parameters
from shared import Logger, TokenizerWrapper, get_device, print_runtime_info, save_json, set_seed


def train(args: argparse.Namespace) -> dict:
    device = get_device(args.device)
    print_runtime_info(device)
    set_seed(args.seed)

    # Load both tokenizers
    tok_fine = TokenizerWrapper(str(Path(args.tokenizer_root) / "fine" / "tokenizer.json"))
    tok_coarse = TokenizerWrapper(str(Path(args.tokenizer_root) / "coarse" / "tokenizer.json"))
    print(f"fine vocab={tok_fine.vocab_size}, coarse vocab={tok_coarse.vocab_size}")

    # Build token streams
    fine_stream = build_token_stream(args.train_file, tok_fine, max_stories=args.max_stories)
    coarse_stream = build_token_stream(args.train_file, tok_coarse, max_stories=args.max_stories)
    print(f"fine stream: {len(fine_stream):,} tokens, coarse stream: {len(coarse_stream):,} tokens")

    # Datasets (same number of samples, drawn independently each step)
    fine_ds = TokenWindowDataset(fine_stream, args.block_size, args.num_samples, seed=args.seed)
    coarse_ds = TokenWindowDataset(coarse_stream, args.block_size, args.num_samples, seed=args.seed + 1)
    fine_loader = DataLoader(fine_ds, batch_size=args.batch_size, shuffle=False, drop_last=True)
    coarse_loader = DataLoader(coarse_ds, batch_size=args.batch_size, shuffle=False, drop_last=True)

    # Model
    model = build_twin_model(
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.block_size,
    ).to(device)
    print(f"Twin model: {count_parameters(model):,} params")
    print(f"  body: {count_parameters(model.body):,}")
    print(f"  fine embed+head: {count_parameters(model.fine_embed) + count_parameters(model.fine_head):,}")
    print(f"  coarse embed+head: {count_parameters(model.coarse_embed) + count_parameters(model.coarse_head):,}")
    print(f"  level embed: {count_parameters(model.level_embeddings):,}")

    # Mixed precision (BF16 on XPU)
    use_amp = device.type == "xpu" or device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    autocast_dtype = torch.bfloat16 if device.type == "xpu" else torch.float16

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    out_dir = Path(args.out_dir) / "twin"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(Path(args.results_dir) / f"train_twin_seed{args.seed}.jsonl")
    save_json(
        {
            "seed": args.seed,
            "device": str(device),
            "args": vars(args),
            "model_params": count_parameters(model),
        },
        Path(args.results_dir) / f"train_twin_config.json",
    )

    model.train()
    step = 0
    running_loss_f = 0.0
    running_loss_c = 0.0
    running_n = 0
    t0 = time.time()

    fine_iter = iter(fine_loader)
    coarse_iter = iter(coarse_loader)

    while step < args.steps:
        # Get one batch from each
        try:
            fine_batch = next(fine_iter)
        except StopIteration:
            fine_iter = iter(fine_loader)
            fine_batch = next(fine_iter)
        try:
            coarse_batch = next(coarse_iter)
        except StopIteration:
            coarse_iter = iter(coarse_loader)
            coarse_batch = next(coarse_iter)

        # Fine forward (level=0) with AMP
        fine_ids = fine_batch["input_ids"].to(device)
        fine_labels = fine_batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            out_f = model(input_ids=fine_ids, level=0, labels=fine_labels)
            loss_f = out_f.loss

        # Coarse forward (level=1) with AMP
        coarse_ids = coarse_batch["input_ids"].to(device)
        coarse_labels = coarse_batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_amp):
            out_c = model(input_ids=coarse_ids, level=1, labels=coarse_labels)
            loss_c = out_c.loss

        # Combined loss
        loss = loss_f + loss_c

        # Sanity check at step 0
        if step == 0:
            expected_f = math.log(tok_fine.vocab_size)
            expected_c = math.log(tok_coarse.vocab_size)
            print(f"initial fine loss={loss_f.item():.3f} (ln(vocab)={expected_f:.3f})")
            print(f"initial coarse loss={loss_c.item():.3f} (ln(vocab)={expected_c:.3f})")
            if abs(loss_f.item() - expected_f) > 1.0 or abs(loss_c.item() - expected_c) > 1.0:
                raise AssertionError("Initial loss far from ln(vocab)")

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.step()

        running_loss_f += loss_f.item()
        running_loss_c += loss_c.item()
        running_n += 1

        if step % args.log_every == 0:
            logger.log(
                step=step,
                loss_fine=loss_f.item(),
                loss_coarse=loss_c.item(),
                loss_total=loss.item(),
                grad_norm=float(grad_norm),
                elapsed=round(time.time() - t0, 2),
            )
            print(
                f"step {step:5d} | fine {loss_f.item():.4f} | coarse {loss_c.item():.4f} | "
                f"total {loss.item():.4f} | grad {float(grad_norm):.2f} | {time.time() - t0:.1f}s"
            )
        step += 1

    model.eval()
    # Save state dict directly to avoid HF tied-weight detection issues
    torch.save(model.state_dict(), out_dir / "pytorch_model.bin")
    # Save config
    model.config.save_pretrained(out_dir)
    # Save tokenizers
    tok_fine.raw.save(str(out_dir / "tokenizer_fine.json"))
    tok_coarse.raw.save(str(out_dir / "tokenizer_coarse.json"))

    summary = {
        "steps": step,
        "mean_fine_loss": running_loss_f / max(1, running_n),
        "mean_coarse_loss": running_loss_c / max(1, running_n),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print("done:", summary)
    save_json(summary, Path(args.results_dir) / "train_twin_summary.json")
    logger.close()
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=320)
    p.add_argument("--num-samples", type=int, default=50_000)
    p.add_argument("--max-stories", type=int, default=None)
    p.add_argument("--train-file", default="data/tinystories_train.txt")
    p.add_argument("--tokenizer-root", default="tokenizers")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--log-every", type=int, default=250)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
