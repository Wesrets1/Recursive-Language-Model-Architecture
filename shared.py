"""Shared runtime helpers: device selection, seeding, tokenizer loading, logging."""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _xla_available() -> bool:
    try:
        import torch_xla  # noqa: F401
        return True
    except Exception:
        return False


def _xla_device():
    """Return the torch_xla device.

    torch_xla 2.7+ registers a PrivateUse1 backend named 'tpu' (torch.device('tpu'));
    older versions expose torch_xla.core.xla_model.xla_device() (type 'xla')."""
    try:
        import torch_xla  # noqa: F401
    except Exception:
        return None
    try:
        import torch_xla.core.xla_model as xm
        return xm.xla_device()
    except Exception:
        pass
    try:
        return torch.device("tpu")
    except Exception:
        return None


def xla_sync() -> None:
    """Flush pending XLA operations (mark_step in older torch_xla, torch_xla.sync in 2.7+)."""
    try:
        import torch_xla.core.xla_model as xm
        xm.mark_step()
        return
    except Exception:
        pass
    try:
        import torch_xla
        torch_xla.sync()
    except Exception:
        pass


def xla_optimizer_step(opt) -> None:
    try:
        import torch_xla.core.xla_model as xm
        xm.optimizer_step(opt)
        return
    except Exception:
        pass
    opt.step()


def get_device(name: str = "auto") -> torch.device:
    """Pick a device. `auto` prefers xpu, then cuda, then xla (TPU), then cpu."""
    name = (name or "auto").lower()
    if name == "auto":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        if _xla_available():
            dev = _xla_device()
            if dev is not None:
                return dev
        return torch.device("cpu")
    if name == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise RuntimeError("XPU requested but not available")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if name in ("xla", "tpu"):
        dev = _xla_device() if _xla_available() else None
        if dev is None:
            raise RuntimeError("XLA/TPU requested but torch_xla is not available")
        return dev
    return torch.device(name)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if _xla_available():
        try:
            import torch_xla.core.xla_model as xm
            xm.set_rng_state(seed)
        except Exception:
            pass


def load_hf_tokenizer(path: str) -> "Tokenizer":
    """Load a trained tokenizer JSON wrapped in a small convenience class."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(path)
    return tok


class TokenizerWrapper:
    """Thin wrapper adding encode/decode helpers and special-token ids."""

    def __init__(self, path: str):
        self.raw = load_hf_tokenizer(path)
        self.pad_id = self.raw.token_to_id("<pad>")
        self.bos_id = self.raw.token_to_id("<s>")
        self.eos_id = self.raw.token_to_id("</s>")
        if self.pad_id is None or self.bos_id is None or self.eos_id is None:
            raise ValueError(f"Tokenizer at {path} is missing special tokens")
        self.vocab_size = self.raw.get_vocab_size()

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.raw.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self.raw.decode(ids, skip_special_tokens=skip_special_tokens)

    def __len__(self) -> int:
        return self.vocab_size


def pick_torch_dtype(device: torch.device) -> torch.dtype:
    return torch.float32


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


class Logger:
    """Tiny append-only JSONL logger for runs in results/."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "a", encoding="utf-8")
        self.t0 = time.time()

    def log(self, **fields: Any) -> None:
        row = {"t": round(time.time() - self.t0, 2), **fields}
        self._f.write(json.dumps(row, default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def print_runtime_info(device: torch.device | None = None) -> None:
    print("python:", sys.version.split()[0])
    print("torch:", torch.__version__)
    print("xpu available:", bool(hasattr(torch, "xpu") and torch.xpu.is_available()))
    print("cuda available:", torch.cuda.is_available())
    if device is not None:
        print("using device:", device)
