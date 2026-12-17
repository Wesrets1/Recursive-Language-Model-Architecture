"""Tests for RLM-1 (pair-bound looped model)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model.rlm import RLMModel, build_rlm, count_parameters, parameter_breakdown  # noqa: E402

VOCAB = 256


def _model(**kw) -> RLMModel:
    torch.manual_seed(0)
    base = dict(d_model=64, n_head=4, n_kv_head=2, core_layers=2, num_loops=3, mlp_width=128,
                embed_dim=32, lite_dim=32, lite_mlp=64, conv_kernel=4, bigram_buckets=256,
                two_level=True, block_size=32, bptt_loops=1)
    base.update(kw)
    return build_rlm(VOCAB, **base).eval()


def test_initial_loss_is_finite():
    model = _model()
    x = torch.randint(0, VOCAB, (2, 16))
    with torch.no_grad():
        out = model(input_ids=x, labels=x)
    assert torch.isfinite(out.loss)
    # with VOCAB=256 and 256 clusters the word term is ln(1)=0, so the loss is ln(VOCAB)
    assert abs(out.loss.item() - math.log(VOCAB)) < 1.0


def test_causality_offset_two():
    model = _model()
    x = torch.randint(0, VOCAB, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % VOCAB
    with torch.no_grad():
        a = model(input_ids=x).logits
        b = model(input_ids=y).logits
    # position t predicts token t+2, so changing tokens >= 10 may only affect positions <= 8
    assert torch.allclose(a[:, :9], b[:, :9], atol=1e-5)
    assert not torch.allclose(a[:, 9:], b[:, 9:], atol=1e-5)


def test_more_loops_than_trained_is_allowed():
    model = _model(num_loops=2)
    x = torch.randint(0, VOCAB, (1, 16))
    with torch.no_grad():
        deeper = model(input_ids=x, num_loops=4).logits
        default = model(input_ids=x).logits
    assert torch.isfinite(deeper).all()
    assert not torch.allclose(deeper, default, atol=1e-5)


def test_logit_lens_reports_every_pass():
    model = _model(num_loops=3)
    x = torch.randint(0, VOCAB, (1, 16))
    with torch.no_grad():
        out = model(input_ids=x, labels=x, logit_lens=True)
    assert len(out.pass_losses) == 3
    assert all(math.isfinite(v) for v in out.pass_losses)


def test_truncated_backprop_trains_last_pass_only():
    model = _model(num_loops=3, bptt_loops=1).train()
    x = torch.randint(0, VOCAB, (2, 16))
    out = model(input_ids=x, labels=x)
    out.loss.backward()
    assert model.core_layers[0].attn.q_proj.weight.grad is not None
    assert model.core_layers[0].attn.q_proj.weight.grad.abs().sum() > 0


def test_nesterov_recurrence_runs():
    model = _model(recurrence="nesterov")
    x = torch.randint(0, VOCAB, (1, 16))
    with torch.no_grad():
        out = model(input_ids=x, labels=x)
    assert torch.isfinite(out.loss)


def test_two_level_softmax_logits_shape():
    model = _model()
    x = torch.randint(0, VOCAB, (1, 16))
    with torch.no_grad():
        logits = model(input_ids=x).logits
    assert logits.shape == (1, 16, VOCAB)


def test_odd_sequence_length_is_rejected():
    model = _model()
    try:
        model(input_ids=torch.randint(0, VOCAB, (1, 15)))
    except ValueError:
        return
    raise AssertionError("odd length should raise")


def test_parameter_breakdown_sums_to_total():
    model = _model()
    total = count_parameters(model)
    parts = sum(parameter_breakdown(model).values())
    assert parts == total, (parts, total)


def test_rlm1_configuration_size():
    model = build_rlm(32768, two_level=False)
    total = count_parameters(model)
    assert 43_000_000 < total < 45_000_000, total
