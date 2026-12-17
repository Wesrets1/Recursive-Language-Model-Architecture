"""RLM-2: pair-downsampled dense transformer (no recurrence).

Pipeline (T tokens -> T/2 pair states -> T tokens):
    tokens [B, T]
      -> tied low-rank embedding: V(32,768) -> 256 -> lite_dim (512)
      -> Prelude-lite (full res): causal depthwise conv (k=8) + ReLU^2 MLP (width 512)
      -> Downsample x2: concat token pairs [x_2i, x_2i+1] -> Linear(2*lite_dim, d_model)
      -> Core (T/2): N distinct decoder layers, d_model 768-1024
           GQA (4 KV heads), RoPE, QK-norm, plain causal SDPA
           ReLU^2 MLP at 2.5d
      -> Upsample x2: one projection per slot (up_a, up_b), slot b also receives
         embed(token 2i+2); interleave, + prelude skip
      -> Coda-lite (full res): causal conv + ReLU^2 MLP (width 512) + RMSNorm
      -> Tied low-rank head: lite_dim -> 256 -> V, chunked dense cross-entropy

Causality: pair state i holds tokens 2i and 2i+1, so position t predicts token t+2.
Position p may depend on tokens <= p+1 only (slot b of pair i also sees token 2i+2).
Run causality_test(model) after any change to the binding / unbinding path.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig


# ---------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def apply_rotary_pos_emb(x, cos, sin):
    """x: [B, H, T, D]; cos/sin: [T, D/2]."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos, sin = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.stack([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).flatten(-2)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        self.dim, self.max_seq_len, self.theta = dim, max_seq_len, theta
        self._cache = None

    def forward(self, seq_len: int, device):
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max {self.max_seq_len}")
        if self._cache is None or self._cache[0].size(0) < seq_len or self._cache[0].device != device:
            inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.dim, 2, device=device).float() / self.dim))
            freqs = torch.outer(torch.arange(seq_len, device=device, dtype=inv_freq.dtype), inv_freq)
            self._cache = (freqs.cos(), freqs.sin())
        return self._cache[0][:seq_len], self._cache[1][:seq_len]


class Attention(nn.Module):
    """Causal GQA with RoPE and QK-norm (fused SDPA, enable_gqa)."""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        hidden, H = config.hidden_size, config.num_attention_heads
        self.num_heads, self.head_dim = H, hidden // H
        self.num_kv_heads = config.num_key_value_heads
        theta = config.rope_parameters.get("rope_theta", 10000.0) if config.rope_parameters else 10000.0
        d = self.head_dim
        self.q_proj = nn.Linear(hidden, H * d, bias=False)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * d, bias=False)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * d, bias=False)
        self.o_proj = nn.Linear(H * d, hidden, bias=False)
        self.q_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(d, config.max_position_embeddings, theta)

    def forward(self, x):
        B, T, _ = x.shape
        H, d = self.num_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, d).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, d).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        cos, sin = self.rotary_emb(T, x.device)
        q, k = apply_rotary_pos_emb(q, cos, sin), apply_rotary_pos_emb(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.num_kv_heads != H)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))


class DecoderLayer(nn.Module):
    """RMSNorm -> attention -> RMSNorm -> ReLU^2 MLP, both with residuals."""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.attn = Attention(config)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, x):
        x = x + self.attn(self.input_layernorm(x))
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(F.relu(self.up_proj(h)).square())


class CausalConv1d(nn.Module):
    """Depthwise causal convolution over the sequence (no bias)."""

    def __init__(self, dim: int, kernel: int = 8):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(dim, dim, kernel, groups=dim, bias=False)

    def forward(self, x):  # [B, T, D]
        y = x.transpose(1, 2)
        y = F.pad(y, (self.kernel - 1, 0))
        return self.conv(y).transpose(1, 2)


class LiteBlock(nn.Module):
    """Causal depthwise conv + narrow ReLU^2 MLP, both with residuals."""

    def __init__(self, dim: int, mlp_width: int, kernel: int = 8):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.conv = CausalConv1d(dim, kernel)
        self.norm2 = RMSNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_width, bias=False)
        self.fc2 = nn.Linear(mlp_width, dim, bias=False)

    def forward(self, x):
        x = x + self.conv(self.norm1(x))
        h = self.norm2(x)
        return x + self.fc2(F.relu(self.fc1(h)).square())


def chunked_cross_entropy(hidden, targets, weight, chunk_size: int = 256) -> torch.Tensor:
    """Dense cross-entropy over the full vocabulary, computed in chunks.

    hidden: [N, E], targets: [N], weight: [V, E]. Avoids materialising [N, V] logits at once.
    """
    n = hidden.shape[0]
    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, n, chunk_size):
        logits = hidden[i:i + chunk_size] @ weight.t()
        total = total + F.cross_entropy(logits.float(), targets[i:i + chunk_size], reduction="sum")
    return total / n


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


class RLM2Model(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 768, n_head: int = 12, n_kv_head: int = 4,
                 core_layers: int = 10, mlp_width: int = 1920, embed_dim: int = 256,
                 lite_dim: int = 512, lite_mlp: int = 512, conv_kernel: int = 8,
                 block_size: int = 1024, loss_offset: int = 2, ce_chunk: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.loss_offset = loss_offset
        self.block_size = block_size
        self.ce_chunk = ce_chunk

        # embedding: V -> embed_dim -> lite_dim
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim)
        self.embed_up = nn.Linear(embed_dim, lite_dim, bias=False)

        # local stage before the core (full resolution)
        self.prelude = LiteBlock(lite_dim, lite_mlp, conv_kernel)

        # learned pair merge: concat two token states -> core width
        self.down = nn.Linear(2 * lite_dim, d_model, bias=False)

        # core: distinct decoder layers at T/2
        core_cfg = LlamaConfig(
            vocab_size=vocab_size, hidden_size=d_model, intermediate_size=mlp_width,
            num_hidden_layers=core_layers, num_attention_heads=n_head, num_key_value_heads=n_kv_head,
            hidden_act="silu", max_position_embeddings=block_size // 2, initializer_range=0.02,
            rms_norm_eps=1e-5, use_cache=False, pad_token_id=0, bos_token_id=1, eos_token_id=2,
            tie_word_embeddings=True, rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
            attention_bias=False, attention_dropout=0.0, mlp_bias=False,
        )
        self.core_layers = nn.ModuleList([DecoderLayer(core_cfg) for _ in range(core_layers)])

        # upsample: one projection per slot; slot b also sees token 2i+2
        self.up_a = nn.Linear(d_model, lite_dim, bias=False)
        self.up_b = nn.Linear(d_model, lite_dim, bias=False)
        self.next_tok_up = nn.Linear(embed_dim, lite_dim, bias=False)

        # local stage after the core (full resolution)
        self.coda = LiteBlock(lite_dim, lite_mlp, conv_kernel)
        self.norm = RMSNorm(lite_dim)

        # head: lite_dim -> embed_dim -> V (tied)
        self.head_down = nn.Linear(lite_dim, embed_dim, bias=False)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)
        self._scale_output_projections()

        self.config = SimpleNamespace(
            vocab_size=vocab_size, d_model=d_model, n_head=n_head, n_kv_head=n_kv_head,
            core_layers=core_layers, mlp_width=mlp_width, embed_dim=embed_dim, lite_dim=lite_dim,
            lite_mlp=lite_mlp, conv_kernel=conv_kernel, block_size=block_size,
            loss_offset=loss_offset, ce_chunk=ce_chunk,
        )
        self.config.save_pretrained = lambda path: json.dump(vars(self.config), open(f"{path}/config.json", "w"), indent=1, default=str)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def _scale_output_projections(self):
        """Depth-scaled init: residual output projections shrink with 1/sqrt(2 * n_layers)."""
        scale = 1.0 / math.sqrt(2.0 * len(self.core_layers))
        with torch.no_grad():
            for layer in self.core_layers:
                layer.attn.o_proj.weight.mul_(scale)
                layer.down_proj.weight.mul_(scale)
            self.head_down.weight.mul_(scale)

    def tie_weights(self):
        self.lm_head.weight = self.embed_tokens.weight
        return self

    def _apply(self, fn, recurse=True):
        # Some backends (XLA/TPU, meta) replace parameters instead of updating them in place,
        # which silently breaks the lm_head <-> embed_tokens tie. Re-tie after every move.
        super()._apply(fn, recurse)
        return self.tie_weights()

    def muon_parameters(self):
        """All 2D matrices except the tied embedding table (Muon); everything else is AdamW."""
        return [p for n, p in self.named_parameters()
                if p.ndim == 2 and n not in ("embed_tokens.weight", "lm_head.weight")]

    def forward(self, input_ids, labels=None, **kwargs):
        B, T = input_ids.shape
        if T % 2:
            raise ValueError("RLM-2 needs an even sequence length")

        emb = self.embed_up(self.embed_tokens(input_ids))  # [B, T, lite_dim]
        pre = self.prelude(emb)  # [B, T, lite_dim]

        # downsample: learned merge of token pairs (concat -> project)
        h = self.down(torch.cat([pre[:, 0::2], pre[:, 1::2]], dim=-1))  # [B, T/2, d_model]
        for layer in self.core_layers:
            h = layer(h)

        # upsample: one projection per slot, slot b also sees token 2i+2
        a = self.up_a(h)
        b = self.up_b(h)
        nxt = self.next_tok_up(self.embed_tokens(input_ids[:, 2::2]))  # [B, P-1, lite_dim]
        nxt = F.pad(nxt, (0, 0, 0, 1))
        out = torch.stack([a, b + nxt], dim=2).flatten(1, 2) + pre

        out = self.coda(out)
        out = self.norm(out)
        hd = self.head_down(out)  # [B, T, embed_dim]

        loss = logits = None
        if labels is None:
            logits = self.lm_head(hd)
        else:
            off = self.loss_offset
            loss = chunked_cross_entropy(
                hd[:, :-off].reshape(-1, hd.shape[-1]).float(),
                labels[:, off:].reshape(-1),
                self.embed_tokens.weight,
                self.ce_chunk,
            )
        return SimpleNamespace(loss=loss, logits=logits, hidden_states=out)


def build_rlm2(vocab_size: int, **options) -> RLM2Model:
    return RLM2Model(vocab_size, **options)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_breakdown(model: RLM2Model) -> dict[str, int]:
    def n(mod):
        return sum(p.numel() for p in mod.parameters())

    return {
        "embedding table": model.embed_tokens.weight.numel(),
        "embed up + head down": n(model.embed_up) + n(model.head_down),
        "prelude-lite": n(model.prelude),
        "downsample": n(model.down),
        "core": n(model.core_layers),
        "upsample + next token": n(model.up_a) + n(model.up_b) + n(model.next_tok_up),
        "coda-lite": n(model.coda),
        "norms": n(model.norm),
    }


@torch.no_grad()
def causality_test(model: RLM2Model, T: int = 32, tol: float = 1e-5) -> dict:
    """Position p may depend on tokens <= p+1 only. Perturb token j and check positions p <= j-2."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, model.vocab_size, (2, T), generator=g).to(dev)
    base = model(ids).hidden_states
    report = {}
    for j in (4, 7, 10, 17, T - 1):
        ids2 = ids.clone()
        ids2[:, j] = (ids2[:, j] + 1) % model.vocab_size
        out = model(ids2).hidden_states
        leak = (out[:, : j - 1] - base[:, : j - 1]).abs().max().item()  # must be ~0
        reach = (out[:, j - 1] - base[:, j - 1]).abs().max().item()  # positive control, should be > 0
        report[j] = {"leak": leak, "reach": reach, "ok": leak <= tol}
    model.train(was_training)
    assert all(r["ok"] for r in report.values()), f"causality violated: {report}"
    return report
