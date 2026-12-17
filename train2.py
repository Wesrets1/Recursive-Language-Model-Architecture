"""Train RLM-2: pair-downsampled dense transformer (no recurrence).

    python train2.py --preset rlm2-20m --steps 2000
    python train2.py --preset rlm2-56m --steps 20000 --compile

Features: Muon on 2D matrices (embeddings excluded) + AdamW on embeddings/norms/gains,
warmup-stable-decay LR with weight EMA, depth-scaled output init, bf16 autocast,
chunked dense cross-entropy, optional torch.compile, sequence-length curriculum,
and a causality leak test before training starts.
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
from model.rlm2 import build_rlm2, causality_test, count_parameters, parameter_breakdown  # noqa: E402
from shared import TokenizerWrapper, get_device, set_seed, xla_sync, xla_optimizer_step  # noqa: E402

CORPORA = {
    "mix": (["data/fineweb_edu_train.jsonl", "data/wikitext_train_clean.txt", "data/math_train.jsonl"],
            ["data/fineweb_edu_val.jsonl", "data/wikitext_val_clean.txt", "data/math_val.jsonl"]),
    "fineweb": ("data/fineweb_edu_train.jsonl", "data/fineweb_edu_val.jsonl"),
    "wikitext": ("data/wikitext_train_clean.txt", "data/wikitext_val_clean.txt"),
    "math": ("data/math_train.jsonl", "data/math_val.jsonl"),
    # reasoning-token corpus: math rewritten as Problem / <think> ... </think> / Answer
    "reason": ("data/math_reason_train.jsonl", "data/math_reason_val.jsonl"),
    "mix-reason": (["data/fineweb_edu_train.jsonl", "data/wikitext_train_clean.txt", "data/math_reason_train.jsonl"],
                   ["data/fineweb_edu_val.jsonl", "data/wikitext_val_clean.txt", "data/math_reason_val.jsonl"]),
}

PRESETS = {
    # ~20M: the ablation / throughput model
    "rlm2-20m": dict(
        d_model=512, n_head=8, n_kv_head=4, core_layers=6, mlp_width=1280,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
    ),
    # ~56M: the first full-size model
    "rlm2-56m": dict(
        d_model=768, n_head=12, n_kv_head=4, core_layers=10, mlp_width=1920,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
    ),
    # ~90M: upper end of the d=1024 range
    "rlm2-90m": dict(
        d_model=1024, n_head=16, n_kv_head=4, core_layers=10, mlp_width=2560,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
    ),
    # ~100M: the reasoning-token model (d=1024, 12 layers, mlp 2304)
    "rlm2-100m": dict(
        d_model=1024, n_head=16, n_kv_head=4, core_layers=12, mlp_width=2304,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
    ),
    "rlm2-100m-mtp": dict(
        d_model=1024, n_head=16, n_kv_head=4, core_layers=12, mlp_width=2304,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
        mtp_heads=2, mtp_weight=0.3,
    ),
    # feature variants of the 20M model (one change at a time)
    "rlm2-20m-mla": dict(
        d_model=512, n_head=8, n_kv_head=4, core_layers=6, mlp_width=1280,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
        attention_type="mla", kv_rank=128, q_rank=0, rope_dim=32,
    ),
    "rlm2-20m-linear": dict(
        d_model=512, n_head=8, n_kv_head=4, core_layers=6, mlp_width=1280,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
        attention_type="linear", linear_chunk=64,
    ),
    "rlm2-20m-window": dict(
        d_model=512, n_head=8, n_kv_head=4, core_layers=6, mlp_width=1280,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
        window=128,
    ),
    "rlm2-20m-mtp": dict(
        d_model=512, n_head=8, n_kv_head=4, core_layers=6, mlp_width=1280,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
        mtp_heads=2, mtp_weight=0.3,
    ),
    "rlm2-20m-all": dict(
        d_model=512, n_head=8, n_kv_head=4, core_layers=6, mlp_width=1280,
        embed_dim=256, lite_dim=512, lite_mlp=512, conv_kernel=8, block_size=1024,
        attention_type="mla", kv_rank=128, q_rank=0, rope_dim=32, window=128,
        mtp_heads=2, mtp_weight=0.3,
    ),
}


def _probe_autocast(candidates, dtype, device):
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
    """torch.optim.Muon orthogonalises in bfloat16; T4 (sm_75) has no native bf16 matmul."""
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
    """Muon on 2D matrices (not the embedding table), AdamW on embeddings, norms and gains."""
    device = next(model.parameters()).device
    fused = device.type in ("xpu", "cuda")
    if a.optimizer == "muon" and not hasattr(torch.optim, "Muon"):
        print("WARNING: torch.optim.Muon is not available in this PyTorch build; using AdamW", flush=True)
        a.optimizer = "adamw"
    if a.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay, fused=fused)
    _ensure_muon_compatible(device)
    muon_params = model.muon_parameters()
    taken = {id(p) for p in muon_params}
    rest = [p for p in model.parameters() if id(p) not in taken]
    return MultiOpt([
        torch.optim.Muon(muon_params, lr=a.lr_muon, weight_decay=a.weight_decay, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(rest, lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay, fused=fused),
    ])


class WeightEMA:
    """Exponential moving average of parameters (decay ramps up over the first steps)."""

    def __init__(self, model, decay: float = 0.999):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model, step: int):
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for n, p in model.named_parameters():
            self.shadow[n].mul_(d).add_(p.detach(), alpha=1.0 - d)

    def state_dict(self):
        return {"decay": self.decay, "shadow": {n: t.cpu() for n, t in self.shadow.items()}}

    def load_state_dict(self, st):
        self.decay = st["decay"]
        self.shadow = {n: t.to(next(iter(self.shadow.values())).device) for n, t in st["shadow"].items()}

    @contextlib.contextmanager
    def apply(self, model):
        backup = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(self.shadow[n])
        try:
            yield
        finally:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    p.copy_(backup[n])


def parse_stages(spec: str | None, block_size: int):
    """'256:0.25,512:0.25,1024:0.5' -> [(256, 0.25), (512, 0.25), (1024, 0.5)]."""
    if not spec:
        return [(block_size, 1.0)]
    stages = []
    for part in spec.split(","):
        length, frac = part.split(":")
        stages.append((int(length), float(frac)))
    total = sum(f for _, f in stages)
    return [(l, f / total) for l, f in stages]


def seq_len_at(step: int, total_steps: int, stages) -> int:
    pos = step / max(1, total_steps)
    acc = 0.0
    for length, frac in stages:
        acc += frac
        if pos < acc:
            return length
    return stages[-1][0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="rlm2-20m", choices=PRESETS)
    p.add_argument("--device", default="auto", choices=["auto", "xpu", "cuda", "xla", "cpu"])
    p.add_argument("--corpus", default="mix", choices=CORPORA)
    p.add_argument("--tokenizer", default=None, help="default: rlm32k-reason for reason corpora, else rlm32k")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3, help="AdamW lr (embeddings, norms, gains)")
    p.add_argument("--lr-muon", type=float, default=5e-3, help="Muon lr (2D matrices)")
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--decay-frac", type=float, default=0.15)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--optimizer", default="muon", choices=["adamw", "muon"])
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--compile", action="store_true", help="torch.compile the model (needs MSVC on Windows)")
    p.add_argument("--seq-stages", default=None, help="sequence-length curriculum, e.g. '256:0.25,512:0.25,1024:0.5'")
    p.add_argument("--attention", default=None, choices=["gqa", "mla", "linear"], help="override attention type")
    p.add_argument("--window", type=int, default=None, help="override sliding window size (0 = off)")
    p.add_argument("--mtp-heads", type=int, default=None, help="override number of MTP heads")
    p.add_argument("--mtp-weight", type=float, default=None, help="override MTP loss weight")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--keep", type=int, default=3)
    p.add_argument("--resume", default="auto")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--run-name", default="rlm2")
    a = p.parse_args()

    device = get_device(a.device)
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
    if a.tokenizer is None:
        a.tokenizer = ("tokenizers/rlm32k-reason/tokenizer.json" if "reason" in a.corpus
                       else "tokenizers/rlm32k/tokenizer.json")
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
    if a.attention is not None:
        arch["attention_type"] = a.attention
    if a.window is not None:
        arch["window"] = a.window or None
    if a.mtp_heads is not None:
        arch["mtp_heads"] = a.mtp_heads
    if a.mtp_weight is not None:
        arch["mtp_weight"] = a.mtp_weight
    block_size = arch.pop("block_size")
    model = build_rlm2(tok.vocab_size, block_size=block_size, **arch).to(device)
    print(f"params {count_parameters(model):,}", flush=True)
    print(f"breakdown {parameter_breakdown(model)}", flush=True)
    print(f"tied embeddings: {model.lm_head.weight is model.embed_tokens.weight}", flush=True)

    # leak test before any long run
    report = causality_test(model, T=min(64, block_size))
    print(f"causality leak test: {'PASS' if all(r['ok'] for r in report.values()) else 'FAIL'} "
          f"(max leak {max(r['leak'] for r in report.values()):.2e})", flush=True)

    if a.compile:
        model = torch.compile(model)

    opt = build_optimizer(model, a)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    ema = WeightEMA(model, a.ema_decay)
    out_dir = Path(a.out_dir or f"checkpoints/{a.run_name}")
    log_path = Path(a.results_dir) / f"train_{a.run_name}.jsonl"
    Path(a.results_dir).mkdir(exist_ok=True)
    stages = parse_stages(a.seq_stages, block_size)

    def lr_at(step):
        if step < a.warmup_steps:
            return (step + 1) / a.warmup_steps
        decay_start = a.steps * (1.0 - a.decay_frac)
        if step < decay_start:
            return 1.0
        return max(0.0, (a.steps - step) / max(1.0, a.steps - decay_start))

    rng = random.Random(a.seed)
    losses: list[float] = []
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
        if "ema" in st:
            ema.load_state_dict(st["ema"])
        start_step = st["step"]
        rng.setstate(st["loop_rng"])
        torch.set_rng_state(st["torch_rng"])
        losses = list(st["loss_tail"])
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
        if a.no_save:
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        weights = to_cpu(model.state_dict())
        atomic_save(weights, out_dir / "pytorch_model.bin")
        atomic_save(to_cpu(ema.shadow), out_dir / "ema_model.bin")
        atomic_save(
            dict(step=done_steps, optimizer=to_cpu(opt.state_dict()), ema=to_cpu(ema.state_dict()),
                 loop_rng=rng.getstate(), torch_rng=torch.get_rng_state(), loss_tail=losses[-50:]),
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
    def evaluate(n_batches=16, use_ema=True):
        model.eval()
        state = torch.get_rng_state()
        torch.manual_seed(0)
        ds = TokenWindowDataset(val_stream, block_size, n_batches * a.batch_size, seed=999)
        vals, mains = [], []
        ctx = ema.apply(model) if use_ema else contextlib.nullcontext()
        with ctx:
            for b in DataLoader(ds, batch_size=a.batch_size, drop_last=True):
                with autocast():
                    out = model(input_ids=b["input_ids"].to(device), labels=b["labels"].to(device))
                vals.append(out.loss.item())
                mains.append(out.main_loss.item() if out.main_loss is not None else out.loss.item())
        torch.set_rng_state(state)
        model.train()
        return {"val_loss": sum(vals) / len(vals), "val_main_loss": sum(mains) / len(mains)}

    if device.type == "xpu":
        sync = torch.xpu.synchronize
    elif is_tpu:
        sync = xla_sync
    else:
        sync = lambda: None
    model.train()
    t_start = time.time()
    t_timed = None
    timed_tokens = 0
    bar = tqdm(total=a.steps, initial=start_step, desc=a.run_name, unit="step", dynamic_ncols=True,
               bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}")
    micro_losses: list[float] = []

    for i, b in enumerate(loader):
        step = start_step + i // a.accum
        micro = i % a.accum
        if micro == 0:
            scale = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * scale
            seq_len = seq_len_at(step, a.steps, stages)
            if step == start_step + 3:
                sync(); t_timed = time.time(); timed_tokens = 0
            opt.zero_grad(set_to_none=True)
            micro_losses.clear()
        ids = b["input_ids"][:, :seq_len].to(device)
        with autocast():
            out = model(input_ids=ids, labels=ids)
            loss = out.loss
        scaler.scale(loss / a.accum).backward()
        micro_losses.append(out.loss.item())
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
            xla_sync()
        else:
            opt.step()
        ema.update(model, step)
        losses.append(sum(micro_losses) / len(micro_losses))
        if t_timed is not None:
            timed_tokens += a.batch_size * a.accum * seq_len
        bar.update(1)
        if (step + 1) % 25 == 0:
            bar.set_postfix(loss=f"{sum(losses[-25:]) / 25:.3f}", seq=seq_len)
        if (step + 1) % a.save_every == 0:
            save(step + 1)
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            res = evaluate(use_ema=True)
            raw = evaluate(use_ema=False)
            row = dict(step=step + 1, train_loss=sum(losses[-50:]) / len(losses[-50:]),
                       val_loss=res["val_loss"], val_loss_raw=raw["val_loss"],
                       val_main_loss=res["val_main_loss"], val_main_loss_raw=raw["val_main_loss"])
            with open(log_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            bar.write(f"step {step + 1}: val loss {res['val_loss']:.3f} (raw {raw['val_loss']:.3f}) "
                      f"main {res['val_main_loss']:.3f}")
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
        peak_mem_gb=round(torch.xpu.max_memory_allocated() / 2**30, 2) if device.type == "xpu" else None,
        train_loss_last50=round(sum(losses[-50:]) / len(losses[-50:]), 3),
        val_loss=round(evaluate(use_ema=True)["val_loss"], 3),
        val_loss_raw=round(evaluate(use_ema=False)["val_loss"], 3),
        val_main_loss=round(evaluate(use_ema=True)["val_main_loss"], 3),
        args=vars(a),
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}), flush=True)
    json.dump(summary, open(Path(a.results_dir) / f"summary_{a.run_name}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
