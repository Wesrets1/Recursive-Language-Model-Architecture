"""RLM-1: pair-bound, compute-lean looped language model.

Pipeline (T tokens -> T/2 pair states -> T tokens):
    tokens [B, T]
      -> low-rank tied embedding (V -> 256) -> up to 512
      -> Prelude-lite: causal depthwise conv (k=8) + narrow ReLU^2 MLP (width 512)
      -> VSA pair binding: s_i = (x_2i * b1 + x_2i+1 * b2) / sqrt(2), up 512 -> 1024
         + pair-bigram hash table (hash of the two tokens -> 256 -> 1024)
      -> Looped core: 2 distinct layers (GQA 16Q/4KV, head_dim 64, ReLU^2 MLP 2.5d),
         recurrence h = A*h + B*e + f(h) (or Nesterov momentum), per-loop RMSNorm gains,
         1..3 loops
      -> Unbinding: norm, one down-projection per slot (1024 -> 2 x 512), interleave, + prelude skip;
         slot b (the odd position) also receives embed(token 2i+2), which is in its past
      -> Coda-lite: causal conv + narrow MLP (width 512) + RMSNorm
      -> Tied low-rank head (512 -> 256 -> V), two-level softmax
         (256 clusters x 128 words, word vectors tied to the embedding table)

Causality: pair state i holds tokens 2i and 2i+1, so position t predicts token t+2.
Position p may depend on tokens <= p+1 only (slot b of pair i also sees token 2i+2).
Run causality_test(model) after any change to the binding / unbinding path.

Decoding: pair i's outputs do not depend on pair i+1, so to get tokens 2i+2 and 2i+3 run the model
on the prefix + [x_2i+2 sampled from slot a] + one pad token, then read slot b of pair i.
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
    """x: [B, H, T, D]; cos/sin: [T, D/2] or [B, T, D/2]."""
    x1, x2 = x[..., ::2], x[..., 1::2]
    if cos.dim() == 2:
        cos, sin = cos[None, None], sin[None, None]
    else:
        cos, sin = cos[:, None], sin[:, None]
    # Cast to the query/key dtype (bf16 under autocast) so the rotation stays in
    # bf16 and does not silently upcast attention inputs to fp32.
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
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
    """Causal grouped-query attention with RoPE (fused SDPA, enable_gqa)."""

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
        self.rotary_emb = RotaryEmbedding(d, config.max_position_embeddings, theta)

    def forward(self, x, position_ids=None):
        B, T, _ = x.shape
        H, d = self.num_heads, self.head_dim
        cos, sin = self.rotary_emb(T, x.device)
        if position_ids is not None:
            cos, sin = cos[position_ids], sin[position_ids]
        q = self.q_proj(x).view(B, T, H, d).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, d).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, d).transpose(1, 2)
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

    def forward(self, x, position_ids=None):
        x = x + self.attn(self.input_layernorm(x), position_ids)
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(F.relu(self.up_proj(h)).square())


class CausalConv1d(nn.Module):
    """Depthwise causal convolution over the sequence."""

    def __init__(self, dim: int, kernel: int = 8):
        super().__init__()
        self.kernel = kernel
        self.conv = nn.Conv1d(dim, dim, kernel, groups=dim, bias=True)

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


class TwoLevelSoftmax(nn.Module):
    """Hierarchical output: 256 clusters x (V/256) words.

    Word vectors are the tied embedding rows; cluster centres are learned. Training
    computes cluster logits plus only the target cluster's word logits."""

    def __init__(self, vocab_size: int, embed_dim: int, num_clusters: int = 256):
        super().__init__()
        assert vocab_size % num_clusters == 0, "vocab_size must be divisible by num_clusters"
        self.num_clusters = num_clusters
        self.cluster_size = vocab_size // num_clusters
        self.cluster_centers = nn.Parameter(torch.randn(num_clusters, embed_dim) * 0.02)

    def loss(self, h, targets, word_weight):
        """h: [B, T, E]; targets: [B, T] word ids; word_weight: [V, E] tied table."""
        cluster_logits = h @ self.cluster_centers.t()  # [B, T, C]
        target_cluster = targets // self.cluster_size
        cluster_loss = F.cross_entropy(cluster_logits.reshape(-1, self.num_clusters), target_cluster.reshape(-1))
        W = word_weight.view(self.num_clusters, self.cluster_size, -1)
        Wc = W[target_cluster]  # [B, T, S, E]
        word_logits = torch.einsum("bte,btse->bts", h, Wc)
        word_loss = F.cross_entropy(word_logits.reshape(-1, self.cluster_size), (targets % self.cluster_size).reshape(-1))
        return cluster_loss + word_loss

    def logits(self, h, word_weight):
        """Full log-probabilities [B, T, V] (normalised): log p(cluster) + log p(word | cluster).

        Matches the training loss, so softmax / sampling over the result is consistent."""
        B, T, _ = h.shape
        C, S = self.num_clusters, self.cluster_size
        cluster_lp = F.log_softmax((h @ self.cluster_centers.t()).float(), dim=-1)  # [B, T, C]
        word_lp = F.log_softmax((h @ word_weight.t()).float().view(B, T, C, S), dim=-1)  # [B, T, C, S]
        return (word_lp + cluster_lp.unsqueeze(-1)).reshape(B, T, C * S)


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


class RLMModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 1024, n_head: int = 16, n_kv_head: int = 4,
                 core_layers: int = 2, num_loops: int = 3, mlp_width: int = 2560,
                 embed_dim: int = 256, lite_dim: int = 512, lite_mlp: int = 512, conv_kernel: int = 8,
                 bigram_buckets: int = 65536, two_level: bool = True, block_size: int = 1024,
                 bptt_loops: int = 1, loss_offset: int = 2, recurrence: str = "stable",
                 momentum_beta: float = 0.5, a_init: float = 0.5):
        super().__init__()
        if not 0.0 < a_init < 1.0:
            raise ValueError("a_init must be in (0, 1)")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_loops = num_loops
        self.bptt_loops = bptt_loops
        self.loss_offset = loss_offset
        self.two_level = two_level
        self.block_size = block_size
        self.recurrence = recurrence
        self.momentum_beta = momentum_beta
        self.a_init = a_init

        # embedding: V -> embed_dim -> lite_dim
        self.embed_tokens = nn.Embedding(vocab_size, embed_dim)
        self.embed_up = nn.Linear(embed_dim, lite_dim, bias=False)

        # prelude-lite
        self.prelude = LiteBlock(lite_dim, lite_mlp, conv_kernel)

        # VSA binding
        self.bind_keys = nn.Parameter(torch.randint(0, 2, (2, lite_dim)).float() * 2 - 1)
        self.bind_up = nn.Linear(lite_dim, d_model, bias=False)

        # pair-bigram hash table
        self.bigram_buckets = bigram_buckets
        if bigram_buckets:
            self.bigram = nn.Embedding(bigram_buckets, embed_dim)
            self.bigram_up = nn.Linear(embed_dim, d_model, bias=False)

        # core: 2 distinct decoder layers (GQA + ReLU^2 MLP)
        core_cfg = LlamaConfig(
            vocab_size=vocab_size, hidden_size=d_model, intermediate_size=mlp_width,
            num_hidden_layers=core_layers, num_attention_heads=n_head, num_key_value_heads=n_kv_head,
            hidden_act="silu", max_position_embeddings=block_size // 2, initializer_range=0.02,
            rms_norm_eps=1e-5, use_cache=False, pad_token_id=0, bos_token_id=1, eos_token_id=2,
            tie_word_embeddings=True, rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
            attention_bias=False, attention_dropout=0.0, mlp_bias=False,
        )
        self.core_layers = nn.ModuleList([DecoderLayer(core_cfg) for _ in range(core_layers)])

        # recurrence: A = exp(-softplus(A_logit)); initialise A to a_init
        self.A_logit = nn.Parameter(torch.full((d_model,), math.log(1.0 / a_init - 1.0)))
        self.B = nn.Parameter(torch.ones(d_model))
        self.loop_gains = nn.Parameter(torch.ones(num_loops, d_model))
        self.core_norm = RMSNorm(d_model)
        if recurrence == "nesterov":
            self.momentum_beta = nn.Parameter(torch.full((d_model,), momentum_beta))

        # unbinding: norm, then one down-projection per slot (a single matmul, split in two)
        self.unbind_norm = RMSNorm(d_model)
        self.unbind_down = nn.Linear(d_model, 2 * lite_dim, bias=False)
        # slot b (position 2i+1, target 2i+3) also sees the embedding of token 2i+2
        self.next_tok_up = nn.Linear(embed_dim, lite_dim, bias=False)

        # coda-lite
        self.coda = LiteBlock(lite_dim, lite_mlp, conv_kernel)
        self.norm = RMSNorm(lite_dim)

        # head: lite_dim -> embed_dim -> V (tied)
        self.head_down = nn.Linear(lite_dim, embed_dim, bias=False)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight
        if two_level:
            self.two_level_head = TwoLevelSoftmax(vocab_size, embed_dim, num_clusters=256)

        self.apply(self._init_weights)
        self.config = SimpleNamespace(
            vocab_size=vocab_size, d_model=d_model, n_head=n_head, n_kv_head=n_kv_head,
            core_layers=core_layers, num_loops=num_loops, mlp_width=mlp_width, embed_dim=embed_dim,
            lite_dim=lite_dim, lite_mlp=lite_mlp, conv_kernel=conv_kernel, bigram_buckets=bigram_buckets,
            two_level=two_level, block_size=block_size, bptt_loops=bptt_loops, loss_offset=loss_offset,
            recurrence=recurrence, momentum_beta=momentum_beta, a_init=a_init,
        )
        self.config.save_pretrained = lambda path: json.dump(vars(self.config), open(f"{path}/config.json", "w"), indent=1, default=str)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def tie_weights(self):
        self.lm_head.weight = self.embed_tokens.weight
        return self

    def _apply(self, fn, recurse=True):
        # Some backends (XLA/TPU, meta) replace parameters instead of updating them in place,
        # which silently breaks the lm_head <-> embed_tokens tie. Re-tie after every move.
        super()._apply(fn, recurse)
        return self.tie_weights()

    def _bigram(self, ids):
        """ids: [B, T] -> pair bigram embedding [B, T/2, d_model]."""
        x1, x2 = ids[:, 0::2].long(), ids[:, 1::2].long()
        # Combine all bits of both ids, then run an integer finaliser so that the high bits reach the
        # low bits before the modulo (otherwise ids that differ only in high bits always collide).
        h = (x1 * 2654435761 + x2 * 2246822519) & 0xFFFFFFFF
        h = h ^ (h >> 16)
        h = (h * 73244475) & 0xFFFFFFFF
        h = h ^ (h >> 16)
        h = (h * 73244475) & 0xFFFFFFFF
        h = h ^ (h >> 16)
        return self.bigram_up(self.bigram(h % self.bigram_buckets))

    def _unbind(self, h, skip, input_ids):
        """h: [B, T/2, d_model] -> [B, T, lite_dim]."""
        B, P, _ = h.shape
        s = self.unbind_down(self.unbind_norm(h)).view(B, P, 2, -1)  # [B, P, 2, lite_dim]
        # token 2i+2 for slot b of pair i; the last pair has no next token in the window (its slot b
        # is outside the loss anyway), so it gets zeros.
        nxt = self.next_tok_up(self.embed_tokens(input_ids[:, 2::2]))  # [B, P-1, lite_dim]
        nxt = F.pad(nxt, (0, 0, 0, 1))  # [B, P, lite_dim]
        slot_a, slot_b = s[:, :, 0], s[:, :, 1] + nxt
        return torch.stack([slot_a, slot_b], dim=2).flatten(1, 2) + skip

    def _head_logits(self, x):
        return self.lm_head(self.head_down(self.norm(x)))

    def forward(self, input_ids, labels=None, num_loops=None, logit_lens=False, **kwargs):
        loops = self.num_loops if num_loops is None else num_loops
        B, T = input_ids.shape
        if T % 2:
            raise ValueError("RLM-1 needs an even sequence length")

        emb = self.embed_up(self.embed_tokens(input_ids))  # [B, T, lite_dim]
        pre = self.prelude(emb)  # [B, T, lite_dim]

        # bind pairs
        x1, x2 = pre[:, 0::2], pre[:, 1::2]
        s = (x1 * self.bind_keys[0] + x2 * self.bind_keys[1]) / math.sqrt(2.0)
        e = self.bind_up(s)
        if self.bigram_buckets:
            e = e + self._bigram(input_ids)

        # recurrence over the core
        A = torch.exp(-F.softplus(self.A_logit))
        h = self.B * e  # start from the injected input (a zero state makes the first pass a no-op)
        prev_h = h
        pass_losses = []
        for loop in range(loops):
            trunc = bool(self.bptt_loops) and self.training and torch.is_grad_enabled() and loop < loops - self.bptt_loops
            with torch.set_grad_enabled(torch.is_grad_enabled() and not trunc):
                hn = self.core_norm(h) * self.loop_gains[min(loop, self.num_loops - 1)]
                x = hn
                for layer in self.core_layers:
                    x = layer(x)
                if self.recurrence == "nesterov":
                    new_h = x + self.momentum_beta * (h - prev_h)
                    prev_h, h = h, new_h
                else:
                    f = x - hn
                    h = A * h + self.B * e + f
            if logit_lens and labels is not None:
                with torch.no_grad():
                    out = self._unbind(h, pre, input_ids)
                    logits = self._head_logits(out)
                    pass_losses.append(F.cross_entropy(
                        logits[:, :-self.loss_offset].reshape(-1, self.vocab_size).float(),
                        labels[:, self.loss_offset:].reshape(-1)).item())

        out = self._unbind(h, pre, input_ids)
        out = self.coda(out)
        out = self.norm(out)
        hd = self.head_down(out)  # [B, T, embed_dim]

        loss = logits = None
        if labels is None:
            logits = self.two_level_head.logits(hd, self.embed_tokens.weight) if self.two_level else self.lm_head(hd)
        else:
            off = self.loss_offset
            if self.two_level:
                loss = self.two_level_head.loss(hd[:, :-off], labels[:, off:], self.embed_tokens.weight)
            else:
                loss = F.cross_entropy(
                    self.lm_head(hd[:, :-off]).reshape(-1, self.vocab_size).float(),
                    labels[:, off:].reshape(-1))
        result = SimpleNamespace(loss=loss, logits=logits, hidden_states=out)
        if logit_lens:
            result.pass_losses = pass_losses
        return result


def build_rlm(vocab_size: int, **options) -> RLMModel:
    return RLMModel(vocab_size, **options)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parameter_breakdown(model: RLMModel) -> dict[str, int]:
    """Parameter counts by part, for reports and the architecture doc."""
    def n(mod):
        return sum(p.numel() for p in mod.parameters())

    return {
        "embedding table": model.embed_tokens.weight.numel(),
        "embed up + head down": n(model.embed_up) + n(model.head_down),
        "prelude-lite": n(model.prelude),
        "bind / unbind": n(model.bind_up) + n(model.unbind_down) + n(model.next_tok_up) + model.bind_keys.numel(),
        "bigram table": n(model.bigram) + n(model.bigram_up) if model.bigram_buckets else 0,
        "looped core": n(model.core_layers),
        "recurrence + norms": model.A_logit.numel() + model.B.numel() + model.loop_gains.numel() + n(model.core_norm) + n(model.norm) + n(model.unbind_norm),
        "coda-lite": n(model.coda),
        "two-level head": n(model.two_level_head) if model.two_level else 0,
    }


@torch.no_grad()
def causality_test(model: RLMModel, T: int = 32, tol: float = 1e-5) -> dict:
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
