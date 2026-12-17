"""Tests for RLM-2 (pair-downsampled dense transformer) and MTP speculative decoding."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model.rlm2 import build_rlm2, causality_test, count_parameters, parameter_breakdown  # noqa: E402

VOCAB = 256


def _model(**kw):
    torch.manual_seed(0)
    base = dict(d_model=64, n_head=4, n_kv_head=2, core_layers=2, mlp_width=128,
                embed_dim=32, lite_dim=32, lite_mlp=64, conv_kernel=4, block_size=32)
    base.update(kw)
    return build_rlm2(VOCAB, **base).eval()


def test_causality_all_variants():
    for kw in (dict(), dict(attention_type="mla", kv_rank=16, rope_dim=8),
               dict(attention_type="linear", linear_chunk=8), dict(window=8),
               dict(mtp_heads=2)):
        model = _model(**kw)
        report = causality_test(model, T=16)
        assert all(r["ok"] for r in report.values()), (kw, report)


def test_parameter_breakdown_sums_to_total():
    model = _model(mtp_heads=2)
    assert sum(parameter_breakdown(model).values()) == count_parameters(model)


def test_mtp_heads_get_gradients():
    model = _model(mtp_heads=2, mtp_weight=0.3).train()
    x = torch.randint(0, VOCAB, (1, 16))
    out = model(input_ids=x, labels=x)
    assert len(out.mtp_losses) == 2
    assert out.main_loss is not None and out.loss > out.main_loss
    out.loss.backward()
    for head in model.mtp_heads_list:
        assert head[0].weight.grad is not None and head[0].weight.grad.abs().sum() > 0


def test_speculative_matches_greedy():
    from generate import generate, generate_speculative
    from shared import TokenizerWrapper

    class _Tok:
        pad_id, bos_id, eos_id = 0, 1, 2
        vocab_size = VOCAB

        def encode(self, text):
            return [3, 4, 5]

        def decode(self, ids):
            return " ".join(map(str, ids))

    model = _model(mtp_heads=2, mtp_weight=0.3)
    tok = _Tok()
    plain = generate(model, tok, "x", max_new=12, temperature=0.0, top_k=0, top_p=1.0, seed=0, device=torch.device("cpu"))
    spec, stats = generate_speculative(model, tok, "x", max_new=12, temperature=0.0, top_k=0, top_p=1.0, seed=0, device=torch.device("cpu"))
    assert plain == spec, (plain, spec)
    assert stats["steps"] > 0
