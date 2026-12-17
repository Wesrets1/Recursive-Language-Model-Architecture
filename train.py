"""Train RLM-1 on the cleaned mixed corpus.

Precision: BF16 autocast on XPU/CUDA (no GradScaler needed); FP16 autocast with a
GradScaler on CUDA devices that do not support BF16 (e.g. Colab T4).

    python train.py --preset rlm-1 --steps 20000
    python train.py --preset rlm-1 --steps 20000 --resume auto   # continue after a crash

Fixes over the first run:
- random loop count per step (sampled in [min_loops, num_loops]) with truncated backprop
  through the last `bptt_loops` passes
- no ACT halting (early exit is an inference-time logit-convergence check)
- warmup -> stable -> linear decay LR schedule
- separate Muon and AdamW learning rates; larger effective batch via accumulation
- cleaned Wikitext, math capped at ~10%, more FineWeb-Edu
- per-pass validation loss (logit lens) logged every `--eval-every` steps
- no sliding window (full causal attention at context 1024)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(".")
from data.dataset import (  # noqa: E402
    TokenWindowDataset, build_token_stream, build_token_stream_jsonl, build_token_stream_wikitext,
)
from model.rlm import build_rlm, count_parameters, parameter_breakdown  # noqa: E402
from shared import TokenizerWrapper, get_device, set_seed, xla_sync, xla_optimizer_step  # noqa: E402

CORPORA = {
    "mix": (["data/fineweb_edu_train.jsonl", "data/wikitext_train_clean.txt", "data/math_train.jsonl"],
            ["data/fineweb_edu_val.jsonl", "data/wikitext_val_clean.txt", "data/math_val.jsonl"]),
    "fineweb": ("data/fineweb_edu_train.jsonl", "data/fineweb_edu_val.jsonl"),
    "wikitext": ("data/wikitext_train_clean.txt", "data/wikitext_val_clean.txt"),
    "math": ("data/math_train.jsonl", "data/math_val.jsonl"),
}

# Named model configurations. `rlm-1` is the first proper model (see ARCHITECTURE.md).
PRESETS = {
    "rlm-1": dict(
        d_model=1024, n_head=16, n_kv_head=4, core_layers=2, num_loops=16, mlp_width=2560,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, bigram_buckets=65536,
        two_level=False, block_size=1024, bptt_loops=1, recurrence="stable",
    ),
    "rlm-1-nesterov": dict(
        d_model=1024, n_head=16, n_kv_head=4, core_layers=2, num_loops=16, mlp_width=2560,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, bigram_buckets=65536,
        two_level=False, block_size=1024, bptt_loops=1, recurrence="nesterov",
    ),
    # small, fast ablation models: same structure, narrower core, shorter context
    "rlm-1-small": dict(
        d_model=512, n_head=8, n_kv_head=2, core_layers=2, num_loops=8, mlp_width=1280,
        embed_dim=128, lite_dim=256, lite_mlp=256, conv_kernel=8, bigram_buckets=16384,
        two_level=False, block_size=512, bptt_loops=1, recurrence="stable", a_init=0.5,
    ),
    "rlm-1-small-deep": dict(
        d_model=512, n_head=8, n_kv_head=2, core_layers=2, num_loops=8, mlp_width=1280,
        embed_dim=128, lite_dim=256, lite_mlp=256, conv_kernel=8, bigram_buckets=16384,
        two_level=False, block_size=512, bptt_loops=1, recurrence="stable", a_init=0.9,
    ),
}


def _probe_autocast(candidates, dtype, device):
    """First device type whose autocast context actually works on this runtime.

    torch_xla 2.7+ renamed the backend from 'xla' to 'tpu' (PrivateUse1), so the accepted
    name differs between Colab images. Probe with a tiny op instead of guessing."""
    for c in candidates:
        try:
            with torch.autocast(c, dtype=dtype):
                x = torch.ones(2, device=device)
                _ = x @ x
            return c
        except Exception:
            continue
    return None


def load_stream(path: str, tok, tag: str, max_docs=None) -> np.ndarray:
    """Tokenize once and cache next to the text file. The cache name includes the document
    limit, so a smoke test with --max-docs can never poison a full run."""
    suffix = f".{tag}.{'all' if max_docs is None else max_docs}.npy"
    cache = Path(path).with_suffix(suffix)
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    print(f"tokenizing {path} -> {cache.name}", flush=True)
    if path.endswith(".jsonl"):
        stream = build_token_stream_jsonl(path, tok, max_docs)
    elif "wikitext" in path:
        stream = build_token_stream_wikitext(path, tok, max_docs)
    else:
        stream = build_token_stream(path, tok, max_stories=max_docs)
    np.save(cache, stream)
    return np.load(cache, mmap_mode="r")


class MultiOpt:
    """Several optimizers behind the interface the trainer uses."""

    def __init__(self, opts):
        self.opts = opts

    @property
    def param_groups(self):
        return [g for o in self.opts for g in o.param_groups]

    def zero_grad(self, set_to_none=True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()

    def state_dict(self):
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, states):
        if len(states) != len(self.opts):
            raise ValueError(f"expected {len(self.opts)} optimizer states, got {len(states)}")
        for o, s in zip(self.opts, states):
            o.load_state_dict(s)


def _ensure_muon_compatible(device) -> None:
    """torch.optim.Muon orthogonalises in bfloat16. T4 (sm_75) has no native bf16 matmul,
    so run Newton-Schulz in float32 on CUDA devices without bf16 support."""
    if device.type != "cuda" or torch.cuda.is_bf16_supported():
        return
    try:
        import torch.optim._muon as _muon
    except Exception:
        return
    if getattr(_muon, "_rlm_fp32_ns", False):
        return

    def _ns_fp32(grad, ns_coefficients, ns_steps, eps):
        a, b, c = ns_coefficients
        ortho = grad.to(dtype=torch.float32, copy=True)
        transposed = ortho.size(0) > ortho.size(1)
        if transposed:
            ortho = ortho.T
        ortho.div_(ortho.norm().clamp(min=eps))
        for _ in range(ns_steps):
            gram = ortho @ ortho.T
            gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
            ortho = torch.addmm(ortho, gram_update, ortho, beta=a)
        if transposed:
            ortho = ortho.T
        return ortho

    _muon._zeropower_via_newtonschulz = _ns_fp32
    _muon._rlm_fp32_ns = True
    print("Muon: bf16 not supported on this GPU, Newton-Schulz runs in float32", flush=True)


def build_optimizer(model, a):
    """Muon on the transformer matrices (lr_muon), fused AdamW on the rest (lr)."""
    device = next(model.parameters()).device
    fused = device.type in ("xpu", "cuda")
    if a.optimizer == "muon" and not hasattr(torch.optim, "Muon"):
        print("WARNING: torch.optim.Muon is not available in this PyTorch build; using AdamW", flush=True)
        a.optimizer = "adamw"
    if a.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay, fused=fused)
    _ensure_muon_compatible(device)
    def _as_list(x):
        return list(x) if isinstance(x, (list, tuple, torch.nn.ModuleList)) else ([x] if x is not None else [])
    layers = _as_list(getattr(model, "blocks", None)) + _as_list(getattr(model, "core_layers", None)) \
        + _as_list(getattr(model, "prelude", None)) + _as_list(getattr(model, "coda", None))
    muon_params = [p for m in layers for p in m.parameters() if p.ndim == 2]
    taken = {id(p) for p in muon_params}
    rest = [p for p in model.parameters() if id(p) not in taken]
    return MultiOpt([
        torch.optim.Muon(muon_params, lr=a.lr_muon, weight_decay=a.weight_decay, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(rest, lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay, fused=fused),
    ])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="rlm-1", choices=PRESETS)
    p.add_argument("--device", default="auto", choices=["auto", "xpu", "cuda", "xla", "cpu"])
    p.add_argument("--corpus", default="mix", choices=CORPORA)
    p.add_argument("--tokenizer", default="tokenizers/rlm32k/tokenizer.json")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accum", type=int, default=8, help="gradient accumulation: micro-batches per optimizer step")
    p.add_argument("--lr", type=float, default=2e-3, help="AdamW learning rate (embeddings, norms, head)")
    p.add_argument("--lr-muon", type=float, default=5e-3, help="Muon learning rate (transformer matrices)")
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--decay-frac", type=float, default=0.15, help="fraction of steps for the final linear decay")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--optimizer", default="muon", choices=["adamw", "muon"])
    p.add_argument("--compile", action="store_true", help="torch.compile the core layers (needs MSVC on Windows)")
    p.add_argument("--min-loops", type=int, default=1, help="minimum passes sampled per step")
    p.add_argument("--a-init", type=float, default=None, help="override the initial recurrence decay A (default from preset)")
    p.add_argument("--bptt-loops", type=int, default=None, help="override how many final loops receive gradients (default from preset)")
    p.add_argument("--num-loops", type=int, default=None, help="override the maximum number of loops (default from preset)")
    p.add_argument("--out-dir", default=None, help="default: checkpoints/<run-name>")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--keep", type=int, default=5, help="numbered checkpoints to keep (step_N/)")
    p.add_argument("--resume", default="auto", help="'auto' = continue from out-dir if a checkpoint exists, 'no' = start fresh")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--run-name", default="rlm-1")
    a = p.parse_args()

    device = get_device(a.device)
    # BF16 where supported (XPU, Ampere+ CUDA); FP16 + GradScaler on older CUDA (T4).
    is_tpu = device.type in ("xla", "tpu")
    use_bf16 = device.type == "xpu" or is_tpu or (device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    amp_device = _probe_autocast(["xla", "tpu"], amp_dtype, device) if is_tpu else device.type
    use_scaler = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    print(f"device {device}  amp {amp_dtype}  autocast {amp_device or 'off'}  grad_scaler {use_scaler}", flush=True)

    def autocast():
        return torch.autocast(amp_device, dtype=amp_dtype) if amp_device else contextlib.nullcontext()
    set_seed(a.seed)
    tok = TokenizerWrapper(a.tokenizer)
    tag = Path(a.tokenizer).parent.name
    train_path, val_path = CORPORA[a.corpus]

    def load_all(paths, max_docs):
        paths = [paths] if isinstance(paths, str) else paths
        parts = [np.asarray(load_stream(q, tok, tag, max_docs)) for q in paths]
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    train_stream = load_all(train_path, a.max_docs)
    val_stream = load_all(val_path, None)
    print(f"train tokens {len(train_stream):,}  val tokens {len(val_stream):,}", flush=True)

    arch = dict(PRESETS[a.preset])
    if a.a_init is not None:
        arch["a_init"] = a.a_init
    if a.bptt_loops is not None:
        arch["bptt_loops"] = a.bptt_loops
    if a.num_loops is not None:
        arch["num_loops"] = a.num_loops
    block_size = arch.pop("block_size")
    model = build_rlm(tok.vocab_size, block_size=block_size, **arch).to(device)
    print(f"params {count_parameters(model):,}", flush=True)
    print(f"breakdown {parameter_breakdown(model)}", flush=True)
    print(f"tied embeddings: {model.lm_head.weight is model.embed_tokens.weight}", flush=True)
    if a.compile:
        for layer in getattr(model, "blocks", getattr(model, "core_layers", [])):
            layer.forward = torch.compile(layer.forward)

    opt = build_optimizer(model, a)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    out_dir = Path(a.out_dir or f"checkpoints/{a.run_name}")
    log_path = Path(a.results_dir) / f"train_{a.run_name}.jsonl"
    Path(a.results_dir).mkdir(exist_ok=True)

    def lr_at(step):
        """Warmup -> stable -> linear decay over the last `decay_frac` of steps."""
        if step < a.warmup_steps:
            return (step + 1) / a.warmup_steps
        decay_start = a.steps * (1.0 - a.decay_frac)
        if step < decay_start:
            return 1.0
        return max(0.0, (a.steps - step) / max(1.0, a.steps - decay_start))

    rng = random.Random(a.seed)
    losses: list[float] = []
    loop_hist: list[float] = []
    start_step = 0
    state_path = out_dir / "train_state.pt"
    if a.resume == "auto" and not a.no_save and state_path.exists():
        model.load_state_dict(torch.load(out_dir / "pytorch_model.bin", map_location="cpu"))
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        try:
            opt.load_state_dict(st["optimizer"])
        except Exception as e:
            print(f"WARNING: optimizer state mismatch ({e}); rebuilding optimizer from scratch", flush=True)
            opt = build_optimizer(model, a)
            for g in opt.param_groups:
                g["base_lr"] = g["lr"]
        start_step = st["step"]
        rng.setstate(st["loop_rng"])
        torch.set_rng_state(st["torch_rng"])
        losses, loop_hist = list(st["loss_tail"]), list(st["loop_tail"])
        print(f"resuming from step {start_step}", flush=True)

    full = TokenWindowDataset(train_stream, block_size, a.batch_size * a.accum * a.steps, seed=a.seed)
    loader = DataLoader(
        torch.utils.data.Subset(full, range(start_step * a.batch_size * a.accum, len(full))),
        batch_size=a.batch_size, drop_last=True, num_workers=0,
    )

    def atomic_save(obj, path: Path):
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)

    def to_cpu(obj):
        """Move tensors to CPU so checkpoints are portable (XLA tensors cannot be pickled directly)."""
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu()
        if isinstance(obj, dict):
            return {k: to_cpu(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_cpu(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(to_cpu(v) for v in obj)
        return obj

    def save(done_steps: int):
        """Latest checkpoint (weights + optimizer + RNG + progress) plus numbered weight copies."""
        if a.no_save:
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        weights = to_cpu(model.state_dict())
        atomic_save(weights, out_dir / "pytorch_model.bin")
        atomic_save(
            dict(step=done_steps, optimizer=to_cpu(opt.state_dict()), loop_rng=rng.getstate(),
                 torch_rng=torch.get_rng_state(), loss_tail=losses[-50:], loop_tail=loop_hist[-50:]),
            out_dir / "train_state.pt",
        )
        model.config.save_pretrained(out_dir)
        tok.raw.save(str(out_dir / "tokenizer.json"))
        snap = out_dir / f"step_{done_steps}"
        snap.mkdir(exist_ok=True)
        atomic_save(weights, snap / "pytorch_model.bin")
        for old in sorted(out_dir.glob("step_*"), key=lambda q: int(q.name[5:]))[: -a.keep]:
            for f in old.iterdir():
                f.unlink()
            old.rmdir()

    @torch.no_grad()
    def evaluate(n_batches=16, logit_lens=False):
        model.eval()
        state = torch.get_rng_state()
        torch.manual_seed(0)  # same windows every evaluation
        ds = TokenWindowDataset(val_stream, block_size, n_batches * a.batch_size, seed=999)
        vals, per_pass = [], []
        for b in DataLoader(ds, batch_size=a.batch_size, drop_last=True):
            with autocast():
                out = model(input_ids=b["input_ids"].to(device), labels=b["labels"].to(device), logit_lens=logit_lens)
            vals.append(out.loss.item())
            if logit_lens:
                per_pass.append(out.pass_losses)
        torch.set_rng_state(state)
        model.train()
        res = {"val_loss": sum(vals) / len(vals)}
        if logit_lens:
            res["pass_losses"] = [round(sum(x[i] for x in per_pass) / len(per_pass), 4) for i in range(len(per_pass[0]))]
        return res

    if device.type == "xpu":
        sync = torch.xpu.synchronize
    elif is_tpu:
        sync = xla_sync
    else:
        sync = lambda: None
    model.train()
    tokens_per_step = a.batch_size * a.accum * block_size
    t_start = time.time()
    t_timed = None
    timed_tokens = 0
    bar = tqdm(total=a.steps, initial=start_step, desc=a.run_name, unit="step", dynamic_ncols=True,
               bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}")
    micro_losses: list[float] = []
    micro_loops: list[float] = []
    hist_len = arch["num_loops"] + 1
    recent_hist = deque(maxlen=100)
    total_hist = np.zeros(hist_len, dtype=np.int64)
    hist_path = Path(a.results_dir) / f"loop_hist_{a.run_name}.json"

    def write_hist(step_no):
        recent = np.sum(recent_hist, axis=0) if recent_hist else np.zeros(hist_len, dtype=np.int64)
        tmp = hist_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(step=step_no, recent_steps=len(recent_hist),
                                       recent=recent.tolist(), total=total_hist.tolist())))
        tmp.replace(hist_path)

    for i, b in enumerate(loader):
        step = start_step + i // a.accum
        micro = i % a.accum
        if micro == 0:
            scale = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * scale
            loops = rng.randint(a.min_loops, arch["num_loops"])
            if step == start_step + 3:  # exclude warmup / compile steps from throughput
                sync(); t_timed = time.time(); timed_tokens = 0
            opt.zero_grad(set_to_none=True)
            micro_losses.clear(); micro_loops.clear()
            step_hist = torch.zeros(hist_len, dtype=torch.long, device=device)
        with autocast():
            out = model(input_ids=b["input_ids"].to(device), labels=b["labels"].to(device), num_loops=loops)
            loss = out.loss
        scaler.scale(loss / a.accum).backward()
        micro_losses.append(out.loss.item())
        micro_loops.append(loops)
        step_hist[loops] += b["input_ids"].numel()
        if micro < a.accum - 1:
            continue
        if use_scaler:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if use_scaler:
            scaler.step(opt)
            scaler.update()
        elif is_tpu:
            xla_optimizer_step(opt)
            xla_sync()  # flush the XLA graph every step so memory does not grow
        else:
            opt.step()
        losses.append(sum(micro_losses) / len(micro_losses))
        loop_hist.append(sum(micro_loops) / len(micro_loops))
        counts = step_hist.cpu().numpy()
        recent_hist.append(counts)
        total_hist += counts
        if (step + 1) % 25 == 0:
            write_hist(step + 1)
        if t_timed is not None:
            timed_tokens += tokens_per_step
        bar.update(1)
        if (step + 1) % 25 == 0:
            bar.set_postfix(loss=f"{sum(losses[-25:]) / 25:.3f}", loops=f"{sum(loop_hist[-25:]) / 25:.1f}")
        if (step + 1) % a.save_every == 0:
            save(step + 1)
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            res = evaluate(logit_lens=True)
            row = dict(step=step + 1, train_loss=sum(losses[-50:]) / len(losses[-50:]), **res)
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            bar.write(f"step {step + 1}: val loss {res['val_loss']:.3f}  per-pass {res['pass_losses']}")
    bar.close()
    sync()
    save(a.steps)
    elapsed = time.time() - (t_timed or t_start)
    if timed_tokens == 0:
        print("nothing left to train (already at the requested step count)", flush=True)
        return
    summary = dict(
        run=a.run_name, preset=a.preset, params=count_parameters(model), steps=a.steps,
        tokens_per_s=round(timed_tokens / elapsed),
        mean_loops=round(sum(loop_hist) / len(loop_hist), 2),
        peak_mem_gb=round(torch.xpu.max_memory_allocated() / 2**30, 2) if device.type == "xpu" else None,
        train_loss_last50=round(sum(losses[-50:]) / len(losses[-50:]), 3),
        val_loss=round(evaluate()["val_loss"], 3), args=vars(a),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}), flush=True)
    json.dump(summary, open(Path(a.results_dir) / f"summary_{a.run_name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
