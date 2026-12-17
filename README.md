# RLM-1 — Recursive Language Model

A small language model built around a **pair-bound looped core**: two tokens are
bound into one pair state, a small stack of transformer layers is applied
repeatedly to the pair states, and the result is unbound back to tokens. RLM-1 is
44.2M parameters. See [ARCHITECTURE.md](./ARCHITECTURE.md) for the full design.

## Layout

```
ARCHITECTURE.md          model design, parameter breakdown, training recipe
model/rlm.py             RLMModel, build_rlm, parameter_breakdown
train.py                 trainer (presets rlm-1 / rlm-1-nesterov, resume, checkpointing)
data/dataset.py          token stream builders and the window dataset
data/*.jsonl, *.txt      raw corpora (FineWeb-Edu, cleaned Wikitext-103, NuminaMath-CoT)
data/*.npy               tokenized caches (regenerated on first use)
eval/loop_usage.py       loop-count distribution and difficulty analysis
tests/test_rlm.py        model tests
shared.py                device selection, seeding, tokenizer wrapper
tokenizers/rlm32k/       the 32k tokenizer
checkpoints/             saved models (git-ignored)
results/                 logs and metrics (git-ignored)
```

## Quick start

```powershell
# environment check (torch 2.15.0+xpu on Intel Arc 140V)
python check_env.py

# tests
python -m pytest tests -q

# train RLM-1 on the mixed corpus
python train.py --preset rlm-1 --steps 20000

# resume after a crash (automatic when a checkpoint exists)
python train.py --preset rlm-1 --steps 20000 --resume auto
```

Checkpoints are written to `checkpoints/<run-name>/` every `--save-every` steps
(weights, optimizer, RNG and progress, so a restart resumes exactly). Validation
loss is appended to `results/train_<run-name>.jsonl` every `--eval-every` steps.

## Presets

| Preset | Params | Structure | Context | Notes |
|---|---|---|---|---|
| `rlm-1` | 44.2M | pair-bound, 2 core layers x 1-16 loops, stable recurrence | 1024 | the first proper model |
| `rlm-1-nesterov` | 44.2M | same, Nesterov momentum recurrence | 1024 | faster variant |

## Data

The `mix` corpus is 425.7M training tokens: FineWeb-Edu (214.2M), cleaned
Wikitext-103 (123.6M) and NuminaMath-CoT (87.9M). Tokenized once with the 32k
tokenizer and cached as `.npy` streams next to the text files.
