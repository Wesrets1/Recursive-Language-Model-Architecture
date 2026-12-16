# Coarse-to-Fine Looped Language Model

Implementation of [CONCEPT-V2.md](./CONCEPT-V2.md).

A coarse transformer drafts text using a heavily compressed tokenizer (C, 32,768
tokens); a fine transformer verifies and corrects the draft in a single parallel
pass using a lightly compressed tokenizer (F, 512 tokens). C is trained by
continuing BPE merges from F, so every coarse token expands deterministically
into a fixed sequence of fine tokens — no alignment problem.

## Layout

```
CONCEPT-V2.md
expansion.py            # deterministic coarse -> fine expansion table
shared.py               # device selection, seeding, tokenizer wrapper, logging
check_env.py            # verify cpu / xpu / cuda device switch
train.py                # minimal causal-LM training loop (fine or coarse)
model/config.py         # shared LlamaConfig factory
model/models.py         # fine / coarse model builders
data/prepare_tinystories.py
data/dataset.py         # token-stream window dataset
tokenizers/train_tokenizers.py
eval/acceptance.py      # Phase 1 go/no-go gate
eval/speed.py           # Phase 2 tokens/sec benchmark
export/to_onnx.py       # Phase 4 ONNX export
tests/                  # expansion + model sanity tests
results/                # run logs and metrics
```

## Quick start

```powershell
# 1. Environment (verified: torch 2.15.0+xpu on Intel Arc 140V)
python check_env.py

# 2. Data: 100k TinyStories train, 5k validation
python data\prepare_tinystories.py --max-train 100000 --max-val 5000

# 3. Tokenizers: F=512, C=32768, expansion table
python tokenizers\train_tokenizers.py --fine-vocab 512 --coarse-vocab 32768 --min-frequency 1

# 4. Sanity tests
python -m pytest tests\ -q

# 5. Train (d=320, 6 layers, 4 heads, ctx 128)
python train.py --kind fine   --device xpu --steps 5000 --n-embd 320 --log-every 250
python train.py --kind coarse --device xpu --steps 5000 --n-embd 320 --log-every 250

# 6. Phase 1 acceptance gate
python eval\acceptance.py --draft-lengths 1 2 4 8 --num-prompts 50

# 7. Phase 2 speed
python eval\speed.py --device xpu --draft-length 4 --new-tokens 64
```

## Model sizes (d=320, 6 layers, 4 heads)

| Model  | Vocab | Parameters |
|--------|-------|------------|
| Fine   | 512   | ~6.6M      |
| Coarse | 32768 | ~16.9M     |

## Notes

- Only standard PyTorch ops (matmul, softmax, RMSNorm, SiLU) are used, so the
  models export to ONNX and run on CPU/XPU.
- C reached exactly 32,768 with `--min-frequency 1`; with the default
  `min_frequency=2` it stops at 24,597 because the corpus has no more frequent pairs.
- `min_frequency=1` is used for the tokenizer step so the coarse vocabulary
  hits the target size.
