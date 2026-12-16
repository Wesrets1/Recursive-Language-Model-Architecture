"""Model builders for the fine (F) and coarse (C) models.

Both are the same small Llama-style architecture from `model.config`; they
differ only in vocabulary size (512 vs 32768), which changes the embedding and
LM-head shapes (output embeddings are tied to the input embeddings).
"""

from __future__ import annotations

from transformers import LlamaForCausalLM

from .config import COARSE_VOCAB_SIZE, FINE_VOCAB_SIZE, build_model, count_parameters


def build_fine_model(**kwargs) -> LlamaForCausalLM:
    kwargs.setdefault("vocab_size", FINE_VOCAB_SIZE)
    return build_model(**kwargs)


def build_coarse_model(**kwargs) -> LlamaForCausalLM:
    kwargs.setdefault("vocab_size", COARSE_VOCAB_SIZE)
    return build_model(**kwargs)


def describe(model: LlamaForCausalLM) -> str:
    cfg = model.config
    return (
        f"LlamaForCausalLM(vocab={cfg.vocab_size}, d={cfg.hidden_size}, "
        f"layers={cfg.num_hidden_layers}, heads={cfg.num_attention_heads}, "
        f"ctx={cfg.max_position_embeddings}, params={count_parameters(model):,})"
    )
