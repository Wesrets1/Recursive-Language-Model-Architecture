# Coarse-to-Fine Looped Language Model

Concept document, working draft, December 2026.

Status: untested concept. Every claim about speed or quality is a hypothesis to be measured.

---

## 0. Instructions for the AI coding agent

Read this whole file before writing code. It is the source of truth for the project.

Rules:

- Work through the roadmap (section 9) in order. Do not skip Phase 1.
- Build both models with Hugging Face `transformers`: a small Llama-style model created from a `LlamaConfig` and trained from scratch, with a short plain PyTorch training loop. nanoGPT (deprecated) and nanochat are reference reading only, not the base.
- Use only standard operations (matmul, softmax, LayerNorm/RMSNorm, GELU/SiLU, plain attention). No custom CUDA kernels, no FlashAttention-only code paths, no Triton.
- Make the device configurable: `cuda`, `xpu` (Intel), or `cpu`. Never hard-code CUDA.
- Keep each change small. Commit after each working step.
- Fix random seeds and log every run (config, seed, metrics) into `results/`.
- Add sanity tests for every model: initial loss is about ln(vocab_size), and a tiny batch can be overfit to near-zero loss.
- If a design decision is unclear or this file seems wrong, stop and ask instead of guessing.
- Explain non-trivial code in comments. The human wants to understand every part of the model.

Suggested repository layout:

```
project/
  CONCEPT.md
  data/                  # TinyStories and tokenized shards
  tokenizers/
    train_tokenizers.py  # trains fine tokenizer F, then coarse tokenizer C
  model/                 # small Llama-style config and model definitions (Hugging Face transformers)
  train.py
  eval/
    acceptance.py        # acceptance-rate measurement (Phase 1)
    speed.py             # tokens/sec benchmark (Phase 2)
  export/
    to_onnx.py           # ONNX export (Phase 4)
  results/               # logs, metrics, plots
```

Environment: Python, PyTorch, Hugging Face `tokenizers`, `datasets` and `transformers`. Training may run on free Colab/Kaggle Nvidia GPUs. Local development machine: Intel Core Ultra 7 256V with Arc 140V integrated GPU (8 GB shared memory), so code must run on `cpu` and `xpu` too.

---

## 1. Summary

A small language model design built around one idea: write fast at a coarse level, then check carefully at a fine level.

A coarse model with a heavily compressed tokenizer produces a quick draft in few steps. A fine model with a lightly compressed tokenizer (a small vocabulary, or raw bytes) reads the whole draft in a single parallel pass, accepts what it finds likely, and corrects the rest. The design targets almost any hardware, including integrated GPUs, phones and CPUs, without depending on Nvidia-specific software.

## 2. Goals and non-goals

Goals:

- Small: fits comfortably in 8 GB of shared memory, and much less once quantized.
- Portable: only standard operations, exportable to ONNX and runnable through OpenVINO, ONNX Runtime, WebGPU or llama.cpp-style runtimes.
- Fast to generate: fewer sequential steps per sentence.
- Self-checking: a second pass that sees the text at character-level detail.
- Knowledge-light (long term): reasoning in the weights, long-tail facts in an external store.

Non-goals (for now):

- Matching GPT-class general knowledge.
- Training a general chat assistant from scratch.
- Competing with frontier models.

## 3. Core idea

Generating text is sequential and slow, because each token needs its own step. Reading text is parallel and fast, because a model can process a whole passage in one pass. This design exploits that asymmetry: a cheap coarse model takes few sequential steps, and a fine model verifies the result in one parallel step.

It is closely related to speculative decoding, with one twist: the draft and the verifier use different tokenizers.

### 3.1 Two tokenizers

- Fine tokenizer F: a small vocabulary (for example 512 to 4k BPE tokens) or raw bytes. Letters stay visible, spelling is easy to check, the output layer is small.
- Coarse tokenizer C: built by continuing the BPE merges on top of F, so that every coarse token expands deterministically into a fixed sequence of fine tokens. Suggested range: 16k to 64k tokens, to be tuned.

The deterministic expansion is the key design choice. A coarse draft can be turned into fine tokens without any alignment problem, so the fine model can score it directly.

Caution: recent tokenizer studies suggest a sweet spot of roughly four bytes per token. Extremely coarse tokens may stop paying off, because they become rare and harder to learn.

### 3.2 Coarse model (the drafter)

A small decoder-only transformer over tokenizer C. It generates a short draft of k coarse tokens (roughly a few words) per cycle.

### 3.3 Fine model (the verifier)

A decoder-only transformer over tokenizer F. It reads the context plus the expanded draft in one forward pass, exactly like processing a prompt, and outputs a next-token distribution at every draft position.

### 3.4 Acceptance rule

- Version 1 (greedy): accept draft fine tokens while each one matches the fine model's top choice (or has probability above a threshold). At the first rejected position, use the fine model's own token, discard the rest of the draft, and start a new cycle.
- Version 2 (sampling): a speculative-sampling style rejection rule that preserves the fine model's output distribution. Needs a derivation comparing coarse and fine probabilities over the same text. Left for later.

### 3.5 The boundary problem

After a correction, the accepted text may end in the middle of a coarse token. Options:

1. Let the fine model continue alone until the next word boundary, then hand control back to the coarse model. Simple, so start here.
2. Re-tokenize the accepted prefix with C and force the remaining fine tokens as a prefix. More efficient, more complex.

## 4. Optional extensions

- Looped core: one small block reused N times, with adaptive N. Hypothesis: loop the coarse model, because drafting is where hard decisions happen, and keep the fine verification pass plain.
- Shared weights between the two models: share the transformer body, keep separate embeddings and output heads. Saves memory, may hurt quality.
- Latent coarse level: replace discrete coarse tokens with continuous vectors, in the spirit of Byte Latent Transformer and Large Concept Models. Much harder to train and verify, so only after the discrete version is understood.
- External knowledge store: retrieve facts instead of memorizing them. Retrieval is not differentiable, so it needs special training tricks.
- Letter awareness: comes naturally from the fine level, which sees characters directly.

## 5. Inference loop

1. Encode the prompt with F, and with C for the coarse model's context.
2. The coarse model drafts k coarse tokens.
3. Expand the draft into fine tokens.
4. The fine model scores the whole draft in one pass.
5. Accept the longest agreeing prefix, then append one corrected fine token.
6. Repeat from the new end of the text.

Each cycle costs k coarse steps plus one fine pass, and yields (accepted fine tokens + 1) tokens. The speedup depends on how long the accepted run is compared with the drafting overhead.

## 6. Training plan

1. Stage 1: train the fine model on text tokenized with F, using a small Llama-style model from a Hugging Face config.
   Suggested starting config (tune later): hidden size 256, 6 layers, 4 attention heads, RoPE, RMSNorm, SwiGLU, tied input/output embeddings, context length 512. Note that the vocabulary size changes the parameter count a lot at this scale, so compare models by total parameters and by bits per byte.
2. Stage 2: train the coarse model on the same text tokenized with C.
3. Stage 3 (optional): sequence-level distillation. Generate text with the fine model and train the coarse model on it, so the drafter imitates the verifier and acceptance rises.
4. Stage 4 (optional): acceptance-aware fine-tuning, rewarding drafts that the fine model accepts.

Start data: TinyStories (`roneneldan/TinyStories`). Start size: 10M to 30M parameters per model.

## 7. Portability plan

- Use only matmul, softmax, LayerNorm or RMSNorm, GELU or SiLU, and standard attention. Avoid FlashAttention-only features and custom kernels, including the fast CUDA versions of Mamba.
- Train on rented or free Nvidia GPUs if needed. The finished weights are hardware-neutral.
- Export both models to ONNX. Run on CPU with ONNX Runtime and on the Intel Arc 140V integrated GPU with OpenVINO. Test WebGPU and a phone later.
- Quantize to int8 or int4 after training, and measure the quality loss.
- Keep the context length and KV cache small and fixed.

## 8. Metrics

- Acceptance: mean accepted fine tokens per cycle, and acceptance by position in the draft.
- Speed: tokens per second on each device, versus the fine model alone.
- Quality: bits per byte (comparable across tokenizers), plus reading samples by hand.
- Memory: parameter count, peak RAM, quantized file size.
- Verification value: how often corrections fix real errors such as spelling and grammar, checked by manual inspection.

## 9. Experiment roadmap

Task checklist (tick items as they are completed):

### Phase 0: setup

- [ ] Create the repository layout above and a Python environment.
- [ ] Install PyTorch and the Hugging Face `transformers`, `tokenizers` and `datasets` libraries.
- [ ] Download TinyStories and create a train/validation split.
- [ ] Confirm the device switch works on `cpu`, and on `xpu` if available.

### Phase 1: acceptance-rate test (go or no-go)

- [ ] Train tokenizer F (for example 512 tokens, or bytes).
- [ ] Train tokenizer C by extending F's merges (try 8k and 32k).
- [ ] Verify that every coarse token expands to a fixed fine sequence (unit test).
- [ ] Train one ~20M-parameter model per tokenizer, with the sanity tests from section 0.
- [ ] Implement `eval/acceptance.py`: draft with the coarse model, expand, score with the fine model, count accepted tokens, report by draft length.
- [ ] Decide go or no-go. If acceptance is very low, the idea fails at small scale. Write the conclusion in `results/`.

### Phase 2: speed check

- [ ] Benchmark tokens per second against the fine model alone, on CPU and on the iGPU.
- [ ] Note: at 20M parameters, software overhead may hide the gains. Treat results with caution.

### Phase 3: looping

- [ ] Add weight-shared looped blocks to the coarse model and compare quality at equal parameter count.

### Phase 4: portability proof

- [ ] Export both models to ONNX.
- [ ] Run them with OpenVINO on the Core Ultra and with ONNX Runtime on CPU.

### Phase 5: distillation

- [ ] Train the coarse model on fine-model outputs and measure the change in acceptance.

### Phase 6: research track

- [ ] Latent coarse level.
- [ ] Retrieval from an external store.
- [ ] A sampling-correct acceptance rule.

## 10. Risks and open questions

- Coarse vocabulary: too large means a costly output layer and rare tokens that are poorly learned.
- Low acceptance: the coarse model may be too weak to draft usefully.
- Overhead eats the gain: speculative methods mainly help large models limited by memory bandwidth. Tiny models may show acceptance without a real speedup. Measure acceptance first.
- Shared blind spots: a likelihood check catches typos and awkward phrasing better than wrong facts that both models believe.
- Memory: two models can double the weights unless they share parameters.
- Boundary handling: corrections that land mid-token add complexity.
- Sampling correctness: the greedy rule is easy, the probabilistic version needs derivation.
- Looped instability: many repeats can make gradients explode or vanish.
- Retrieval training: lookups are not differentiable.

## 11. Related work to read

- Speculative decoding (Leviathan et al. 2023; Chen et al. 2023), plus Medusa and EAGLE.
- Speculative or assisted decoding with different vocabularies for draft and target models (for example Hugging Face's universal assisted generation).
- Byte Latent Transformer (Meta, 2024) and Large Concept Models (Meta, 2024).
- Hierarchical Reasoning Model (2025) and Universal Transformers (2018).
- Latent reasoning with recurrent depth (Huginn, 2025).
- TinyStories (Eldan and Li, 2023), and Karpathy's nanoGPT and nanochat as reference reading (nanoGPT is deprecated in favor of nanochat).

Titles and years are from memory, so verify them on arXiv before citing.
