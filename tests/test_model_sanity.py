"""Model sanity tests from CONCEPT-V2 section 0.

- Initial loss is about ln(vocab_size).
- A tiny batch can be overfit to near-zero loss.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model.config import COARSE_VOCAB_SIZE, FINE_VOCAB_SIZE, build_model, count_parameters  # noqa: E402


def _tiny_overfit(vocab_size: int, steps: int = 120, block: int = 32) -> float:
    torch.manual_seed(0)
    model = build_model(vocab_size, n_layer=2, n_head=2, n_embd=64, block_size=block)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x = torch.randint(0, vocab_size, (4, block))
    y = x.clone()
    for _ in range(steps):
        out = model(input_ids=x, labels=y)
        opt.zero_grad(set_to_none=True)
        out.loss.backward()
        opt.step()
    return out.loss.item()


@pytest.mark.parametrize("vocab_size", [FINE_VOCAB_SIZE, COARSE_VOCAB_SIZE])
def test_initial_loss_matches_ln_vocab(vocab_size: int):
    torch.manual_seed(0)
    model = build_model(vocab_size, n_layer=2, n_head=2, n_embd=64, block_size=32)
    x = torch.randint(0, vocab_size, (2, 16))
    with torch.no_grad():
        loss = model(input_ids=x, labels=x).loss.item()
    assert abs(loss - math.log(vocab_size)) < 0.5, f"loss {loss:.3f} vs ln(vocab) {math.log(vocab_size):.3f}"


def test_tiny_model_overfits_a_batch():
    loss = _tiny_overfit(FINE_VOCAB_SIZE)
    assert loss < 0.1, f"overfit loss still {loss:.4f}"


def test_coarse_head_is_untied_wide_and_tied_to_input():
    fine = build_model(FINE_VOCAB_SIZE)
    coarse = build_model(COARSE_VOCAB_SIZE)
    assert count_parameters(coarse) > count_parameters(fine)
    assert coarse.get_output_embeddings().weight is coarse.get_input_embeddings().weight
    assert fine.get_output_embeddings().weight is fine.get_input_embeddings().weight


def test_forward_on_xpu_if_available():
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU not available")
    model = build_model(FINE_VOCAB_SIZE, n_layer=1, n_head=2, n_embd=32, block_size=16).to("xpu")
    x = torch.randint(0, FINE_VOCAB_SIZE, (1, 8), device="xpu")
    loss = model(input_ids=x, labels=x).loss
    assert torch.isfinite(loss)
