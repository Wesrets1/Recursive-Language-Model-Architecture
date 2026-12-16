"""Shared model configuration for the coarse-to-fine looped LM.

Both models are small Llama-style decoders built from Hugging Face
`LlamaConfig`. They share every architectural setting except `vocab_size`
(coarse tokenizer C vs fine tokenizer F).
"""

from __future__ import annotations

from transformers import LlamaConfig, LlamaForCausalLM

# Tokenizer special token layout (identical in F and C because C extends F).
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2

FINE_VOCAB_SIZE = 512
COARSE_VOCAB_SIZE = 32768

# Defaults from CONCEPT-V2 section 6 (tune later).
DEFAULT_N_LAYER = 6
DEFAULT_N_HEAD = 4
DEFAULT_N_EMBD = 256
DEFAULT_BLOCK_SIZE = 512
DEFAULT_INTERMEDIATE_SIZE = 688  # ~ 8/3 * 256, rounded to a multiple of 16
DEFAULT_ROPE_THETA = 10000.0
DEFAULT_RMS_NORM_EPS = 1e-5


def make_config(
    vocab_size: int,
    *,
    n_layer: int = DEFAULT_N_LAYER,
    n_head: int = DEFAULT_N_HEAD,
    n_embd: int = DEFAULT_N_EMBD,
    intermediate_size: int | None = DEFAULT_INTERMEDIATE_SIZE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    rope_theta: float = DEFAULT_ROPE_THETA,
    rms_norm_eps: float = DEFAULT_RMS_NORM_EPS,
    dropout: float = 0.0,
    tie_word_embeddings: bool = True,
) -> LlamaConfig:
    """Build a LlamaConfig for the given vocabulary size."""
    if n_embd % n_head != 0:
        raise ValueError(f"n_embd ({n_embd}) must be divisible by n_head ({n_head})")
    if intermediate_size is None:
        intermediate_size = ((8 * n_embd // 3) // 16) * 16 or 16

    return LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=n_embd,
        intermediate_size=intermediate_size,
        num_hidden_layers=n_layer,
        num_attention_heads=n_head,
        num_key_value_heads=n_head,  # MHA at this scale
        hidden_act="silu",  # SwiGLU MLP
        max_position_embeddings=block_size,
        initializer_range=0.02,
        rms_norm_eps=rms_norm_eps,
        use_cache=True,
        pad_token_id=PAD_TOKEN_ID,
        bos_token_id=BOS_TOKEN_ID,
        eos_token_id=EOS_TOKEN_ID,
        tie_word_embeddings=tie_word_embeddings,
        # transformers >= 5.0 stores RoPE settings here
        rope_parameters={"rope_theta": rope_theta, "rope_type": "default"},
        attention_bias=False,
        attention_dropout=dropout,
        mlp_bias=False,
    )


def build_model(vocab_size: int, **config_kwargs) -> LlamaForCausalLM:
    """Instantiate a randomly initialized LlamaForCausalLM."""
    return LlamaForCausalLM(make_config(vocab_size, **config_kwargs))


def count_parameters(model) -> int:
    """Number of trainable parameters (embedding and LM head may be tied)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
