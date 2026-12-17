# RLM-1 — Recursive Language Model 1

RLM-1 is a **pair-bound, compute-lean looped language model**: 31.0M parameters,
built to maximise tokens per unit of compute. Two tokens are bound into one
pair state with Vector Symbolic Architecture (VSA) binding, so the looped core
runs on half the sequence; a lite prelude and coda handle full-resolution local
mixing.

```
tokens [B, T]
  -> low-rank tied embedding: V(32,768) -> 256 -> up to 512
  -> Prelude-lite: causal depthwise conv (k=8) + narrow ReLU^2 MLP (width 512)
  -> VSA pair binding: s_i = (x_2i * b1 + x_2i+1 * b2) / sqrt(2), up 512 -> 1024
     + pair-bigram hash table (hash of the two tokens -> 256 -> 1024)
  -> Looped core: 2 distinct layers, 1-3 loops
       GQA 16 Q-heads / 4 KV-heads, head_dim 64, fused SDPA
       ReLU^2 MLP, width 2560 (2.5d)
       recurrence h = A*h + B*e + f(h), A = exp(-softplus(a)), per-channel
       per-loop RMSNorm gains
  -> Unbinding: down 1024 -> 512, multiply by keys u1/u2, interleave, + prelude skip
  -> Coda-lite: causal conv + narrow MLP (width 512) + RMSNorm
  -> Tied low-rank head: 512 -> 256 -> V
     two-level softmax: 256 clusters x 128 words
  -> Loss on positions t+2 (pair state i predicts tokens 2i+2 and 2i+3)
```

## Configuration

| Setting | Value |
|---|---|
| Parameters | 31,022,592 |
| Vocabulary | 32,768 (byte-level BPE trained on the cleaned mix; digits split individually) |
| d_model (core) | 1024 |
| Attention heads | 16 (head dim 64) |
| KV heads | 4 (grouped-query attention) |
| Core MLP | ReLU^2, width 2560 (2.5d) |
| Core layers | 2 distinct, cycled for 1-3 loops |
| Prelude / coda | lite: causal depthwise conv (k=8) + ReLU^2 MLP width 512 |
| Embedding | 32,768 x 256, tied input/output, up/down projections to 512 |
| Bigram table | 16,384 buckets x 256 |
| Recurrence | stable: h = A*h + B*e + f(h); optional Nesterov momentum |
| Output | two-level softmax: 256 clusters x 128 words |
| Context length | 1024 tokens (512 pair states) |
| Objective | next-token prediction at offset t+2 |

## Parameter breakdown

| Part | Parameters | Share |
|---|---|---|
| Looped core (2 layers) | 15,732,736 | 50.7% |
| Embedding table (32,768 x 256) | 8,388,608 | 27.0% |
| Bigram table (16,384 x 256 + up) | 4,456,448 | 14.4% |
| Bind / unbind projections + keys | 1,050,624 | 3.4% |
| Prelude-lite | 529,920 | 1.7% |
| Coda-lite | 529,920 | 1.7% |
| Embed up + head down | 262,144 | 0.8% |
| Two-level cluster centres (256 x 256) | 65,536 | 0.2% |
| Recurrence + norms | 6,656 | 0.0% |
| **Total** | **31,022,592** | |

## How it works

- **Pair binding:** two adjacent prelude outputs are multiplied by fixed bipolar
  keys and summed, then projected up to the core width. The core sees T/2 states,
  so its attention and MLP run on half the tokens.
- **Causality:** pair state `i` holds tokens `2i` and `2i+1`, so it may only
  predict tokens `>= 2i+2`. The loss offset is 2.
- **Unbinding:** the core output is projected down, multiplied by two unbind keys,
  interleaved back to T positions, and added to the prelude skip connection.
- **Stable recurrence:** `h = A*h + B*e + f(h)` with a learned per-channel decay
  `A = exp(-softplus(a))`, input gain `B`, and per-loop RMSNorm gains. An optional
  Nesterov momentum variant (`recurrence="nesterov"`) uses
  `state = out + beta*(state - prev_state)`.
- **Random loop count:** 1-3 loops sampled per training step.
- **Truncated backprop:** only the last loop gets gradients (`bptt_loops=1`);
  earlier loops run under `no_grad`.
- **Two-level softmax:** 256 cluster logits plus only the target cluster's 128
  word logits, with word vectors tied to the embedding table.
- **Bigram hash table:** a sparse lookup of token-pair hashes added to the bound
  state, zero matmul FLOPs.

## Training recipe

| Setting | Value |
|---|---|
| Optimizer | Muon on the transformer matrices (lr 5e-3), fused AdamW on the rest (lr 2e-3) |
| LR schedule | 200-step warmup, stable phase, linear decay over the last 15% |
| Weight decay | 0.1 |
| Precision | BF16 autocast (no GradScaler) |
| Batch | 1 micro-batch x 8 accumulation = 8,192 tokens per step |
| Gradient checkpointing | off |
| `torch.compile` | optional (`--compile`, needs MSVC on Windows) |

Measured on the Intel Arc 140V (batch 1, context 1024, 3 loops, bptt 1):
about 0.09 s/step per micro-batch, ~11,000 tokens/s, 0.8 GB peak memory.

## Data

The `mix` corpus is 425.7M training tokens and 2.0M validation tokens:

| Source | Tokens | Share | Content |
|---|---|---|---|
| FineWeb-Edu | 214.2M | 50% | 200,000 educational web documents |
| Wikitext-103 (cleaned) | 123.6M | 29% | Wikipedia articles, artifacts removed |
| NuminaMath-CoT | 87.9M | 21% | 150,000 step-by-step math problems |

Tokenized once with the 32k tokenizer and cached as `.npy` streams next to the
text files. Training samples random windows of `block_size + 1` tokens.

## Files

| Path | Purpose |
|---|---|
| `model/rlm.py` | the model: `RLMModel`, `build_rlm`, `parameter_breakdown` |
| `train.py` | trainer with presets (`rlm-1`, `rlm-1-nesterov`), resume, checkpointing |
| `data/dataset.py` | tokenizers-to-stream builders and the window dataset |
| `data/clean_wikitext.py` | removes Wikitext-103 artifacts |
| `data/tokenize_mix.py` | tokenizes the cleaned mix with the 32k tokenizer |
| `tokenizers/train_tokenizer.py` | trains the 32k byte-level BPE tokenizer |
| `eval/loop_usage.py` | loop-count distribution and difficulty analysis |
| `tests/test_rlm.py` | model tests |
| `shared.py` | device selection, seeding, tokenizer wrapper |
| `tokenizers/rlm32k/tokenizer.json` | the 32k tokenizer |
