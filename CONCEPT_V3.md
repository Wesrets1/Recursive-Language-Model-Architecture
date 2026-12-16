# CONCEPT_V3: Twin-Scale Looped Memory Model

Concept document, working draft, December 2026. Working title; rename freely.

Status: untested concept. Every claim about speed, quality or memory is a hypothesis to be measured. This file supersedes `CONCEPT.md` where they conflict. `CONCEPT.md` stays the reference for the Phase 1 acceptance test details.

---

## 0. Instructions for the AI coding agent

Read this whole file before writing code. It is the source of truth for the project.

Rules:

- Work through the roadmap (section 10) in order. Each phase ends with a gate. Do not start the next phase until the gate result is written into `results/`.
- Build models with Hugging Face `transformers` building blocks and plain PyTorch. Write custom modules (looped block, memory layer) as small, readable classes. nanoGPT (deprecated) and nanochat are reference reading only.
- Use only standard operations: matmul, softmax, LayerNorm/RMSNorm, GELU/SiLU, plain attention, `gather`, `topk`, embedding lookups. No custom CUDA kernels, no Triton, no FlashAttention-only code paths.
- Make the device configurable: `cuda`, `xpu` (Intel), or `cpu`. Never hard-code CUDA.
- Keep each change small. Commit after each working step.
- Fix random seeds and log every run (config, seed, metrics) into `results/`.
- Add sanity tests for every model: initial loss is about ln(vocab_size), and a tiny batch can be overfit to near-zero loss.
- Change one thing at a time. Every new component must be compared against the previous phase's model at equal total parameters and, separately, at equal compute.
- If a design decision is unclear or this file seems wrong, stop and ask instead of guessing.
- Explain non-trivial code in comments. The human wants to understand every part of the model.

Suggested repository layout:

```
project/
  CONCEPT.md
  CONCEPT_V3.md
  data/                   # TinyStories, synthetic fact data, tokenized shards
  tokenizers/
    train_tokenizers.py   # fine tokenizer F, then coarse tokenizer C
  model/
    config.py
    looped_block.py       # shared block, loop-index signal, input injection
    memory_layer.py       # product-key memory (dynamic lookup)
    ngram_tables.py       # hashed byte n-gram embedding tables (static lookup)
    twin_model.py         # shared body, coarse and fine heads
  train.py
  eval/
    acceptance.py         # draft/verify acceptance rate
    knowledge_probe.py    # synthetic fact recall vs table size
    reasoning_probe.py    # algorithmic tasks vs loop count
    speed.py              # tokens/sec and memory
  export/
    to_onnx.py
  results/
```

Environment: Python, PyTorch, Hugging Face `tokenizers`, `datasets` and `transformers`. Training may run on free Colab/Kaggle Nvidia GPUs. Local development machine: Intel Core Ultra 7 256V with Arc 140V integrated GPU (8 GB shared memory), so code must run on `cpu` and `xpu` too.

---

## 1. Summary

The design fuses three ideas into one small model:

1. A looped core: a small block of weights reused many times, so depth of computation costs little memory.
2. Large lookup tables: sparse memory that stores facts as table rows, so knowledge capacity grows without growing compute.
3. Twin tokenizers: a coarse tokenizer for fast drafting and a fine tokenizer for careful verification, both served by the same shared body.

The thesis: reasoning needs compute but few parameters, and knowledge needs parameters but little compute. Separate them. Spend loops on reasoning, spend table rows on knowledge, and keep the always-loaded weights tiny.

## 2. Goals, targets and honest expectations

Goals:

- Small always-resident footprint (the looped core), with large but sparsely accessed tables that can live in RAM or on SSD.
- Portable: standard operations only, exportable to ONNX and runnable via OpenVINO, ONNX Runtime, WebGPU or llama.cpp-style runtimes. Independent of Nvidia software.
- Fast generation through coarse drafting and parallel verification.
- Character-level awareness through the fine level.

Reference point (not a promise): a small recent model such as Gemma 4 E4B, which per its model card has 4.5B effective parameters (about 8B with embeddings) and 69.4% on MMLU Pro. The ambition is to approach that class on reasoning at a fraction of the always-loaded memory.

Honest expectations:

- Matching 8B to 32B models on general ability: not expected from architecture alone. Quality is capped by what the model has seen and the capacity it has.
- Facts cannot be compressed below a floor. Published capacity studies (Allen-Zhu and Li, from memory) suggest roughly 2 bits of factual knowledge per parameter, so knowledge must live in the tables, and the tables must be large to hold much.
- Looped models have so far shown strength mainly on narrow reasoning tasks. General chat quality from a looped model is unproven.
- A solo, small-scale build can test each idea separately at 20M to 100M parameters. Scaling up (distillation, billions of tokens) needs rented GPU time and a real budget.

Non-goals (for now): a general chat assistant, frontier benchmark results, matching a large model's world knowledge.

## 3. Architecture overview

```
text
  |
  +-- fine tokenizer F (bytes or small BPE)
  +-- coarse tokenizer C (BPE merges built on F)
  |
input stage:  token embeddings + hashed byte n-gram tables (static lookup)
  |
looped core:  shared block x T loops
              - input injection each loop
              - loop-index signal
              - level signal (coarse or fine)
              - dynamic memory layer (product-key lookup) at chosen loops
  |
heads:        coarse head over C   |   fine head over F
```

One shared body, two views of the text. A level signal (a learned embedding added to the hidden state) tells the body whether it is working at the coarse or fine scale.

## 4. Components

### 4.1 Twin tokenizers

- Fine tokenizer F: raw bytes or a small BPE vocabulary (512 to 4k). Letters stay visible.
- Coarse tokenizer C: built by continuing BPE merges on top of F, so every coarse token expands deterministically into a fixed sequence of fine tokens (16k to 64k tokens, to be tuned).
- Recent tokenizer studies suggest a sweet spot of roughly four bytes per token. Extremely coarse tokens may stop paying off.

### 4.2 Static lookup tables (input stage)

Hashed byte n-gram embedding tables: for each position, hash the last n bytes (for example n = 2, 3, 4, 5) into a table of learned vectors and add them to the token embedding. This idea appears in Byte Latent Transformer's patch embeddings and in per-layer embeddings used by Gemma.

- Works at both levels: a coarse token expands to a known byte sequence, so its n-gram lookups are well defined.
- Can replace a huge coarse input embedding with a table lookup plus a small token embedding.
- Holds local facts, spelling and common phrases cheaply.

### 4.3 Looped core

- One transformer block (or a small stack of 2 to 4 blocks) reused T times.
- Input injection: the embedded input is fed again at every loop, to keep the loop anchored to the text (as in recurrent-depth models such as Huginn).
- Loop-index signal: a learned embedding or per-loop norm scale, so the block knows which iteration it is on.
- Start with fixed T per level, for example T_coarse = 8 and T_fine = 2. Make T adaptive only after fixed T works.
- Training uses random T per batch and backpropagates only through the last few loops, which keeps memory and gradients manageable.

### 4.4 Dynamic memory layer (inside the loop)

A product-key memory (Lample et al. 2019; Meta's "Memory Layers at Scale", 2024):

- Build a query from the hidden state.
- Split it into two halves, match each half against a small set of sub-keys, and combine to find the top-k slots among millions without scoring all of them.
- Read the weighted sum of the selected value vectors and add it to the hidden state.

Start with one memory layer used at one or two chosen loops. Needs a separate optimizer setting: table rows receive sparse gradients, so they typically need a higher learning rate, and slot usage must be monitored to avoid dead slots.

Illustrative sizing: 4M slots x 512 dimensions is about 2B parameters, roughly 1 GB at 4-bit. Only a few rows are touched per token.

### 4.5 Heads and sharing

- Two input embedding sets and two output heads (coarse and fine) around one shared body.
- Training loss is the sum of the coarse and fine next-token losses on the same text, weighted (start 1:1).
- Hypothesis: loop more for coarse drafting (sequential, expensive per step, quality drives acceptance), loop less for fine verification (one parallel pass).

## 5. Inference loop

1. Encode the prompt with F and with C.
2. Coarse mode (more loops): draft k coarse tokens.
3. Expand the draft deterministically into fine tokens.
4. Fine mode (fewer loops): score the whole draft in one parallel pass.
5. Accept the longest agreeing prefix (greedy rule first: draft token equals the fine model's top choice, or probability above a threshold), then append one corrected fine token.
6. Boundary handling: if a correction lands mid coarse token, let fine mode continue alone to the next word boundary, then switch back to coarse mode.
7. Repeat.

Speculative research idea (Phase 8): positions where the fine pass rejects the draft mark where more loops were needed, which could train an adaptive-depth mechanism without a separate halting objective.

## 6. Training plan

Small-scale (Phases 1 to 6):

- Data: TinyStories for language; synthetic fact data for the knowledge probe; synthetic algorithmic tasks for the reasoning probe.
- Model sizes: 20M to 100M parameters counting everything, with table sizes from 64k to 1M slots at 128 to 256 dimensions.
- Optimizer: AdamW for the body; separate learning rate (and optionally sparse updates) for table rows.
- Precision: bf16/fp32 for experiments. Quantization-aware or BitNet-style low-precision training is a later research track.

Large-scale (Phase 7, needs budget):

- Distill from a strong open teacher (for example an Apache 2.0 licensed Gemma 4 model) using billions of tokens.
- Add reinforcement learning for reasoning later.
- Budget realistically: thousands of dollars of rented GPU time.

## 7. Portability plan

- Operations used: matmul, softmax, norms, activations, attention, `gather`, `topk`, embedding lookups. All have ONNX equivalents.
- Adaptive loop counts are awkward in ONNX. Export fixed-T variants (for example T = 2, 4, 8) as separate graphs, or unroll the loop at export.
- Tables: store quantized (int8/int4), memory-map them, and keep hot rows cached in RAM. Random SSD reads are slow, so the first target is tables that fit in RAM.
- Run both coarse and fine modes from one exported model with a mode input, or export two graphs sharing weights.
- Train anywhere (including Nvidia cloud GPUs). The finished weights are hardware-neutral.
- Test on: CPU (ONNX Runtime), Intel Arc 140V iGPU (OpenVINO), then WebGPU or a phone.

## 8. Metrics

- Quality: bits per byte on held-out text (comparable across tokenizers). Always report total parameters, always-resident parameters and table parameters separately.
- Knowledge: recall accuracy on synthetic facts versus table size and versus an equal-parameter dense baseline.
- Reasoning: accuracy on algorithmic tasks (multi-digit addition, sorting, simple graph or logic tasks) versus loop count.
- Acceptance: mean accepted fine tokens per draft cycle, and acceptance by draft position.
- Speed: tokens per second per device, versus a baseline model of equal quality.
- Memory: always-resident size, table size, peak RAM, quantized file sizes.
- Table health: fraction of slots used, usage entropy.

## 9. Evaluation rules

- Compare at equal total parameters and, separately, at equal compute per token. A looped model with fewer unique weights should be judged against a larger plain model at equal compute, and against a smaller plain model at equal parameters.
- Run at least 3 seeds for any result that drives a go or no-go decision.
- Plot loss against parameters (scaling curve) at 3 sizes, not a single point. Small-scale wins that disappear when scaled are common.

## 10. Roadmap with gates

Phase numbers here replace those in `CONCEPT.md`.

### Phase 0: setup

- [ ] Repository layout, Python environment, PyTorch, Hugging Face libraries.
- [ ] Download TinyStories, create train/validation split.
- [ ] Confirm the device switch works on `cpu` (and `xpu` if available).
- [ ] Build the synthetic fact dataset and the algorithmic task generators (used from Phase 2 on).

### Phase 1: twin-tokenizer acceptance test

- [ ] Train tokenizers F and C (C built on F's merges), with a unit test that each coarse token expands to a fixed fine sequence.
- [ ] Train two separate small plain transformers (one per tokenizer), with the sanity tests.
- [ ] Implement `eval/acceptance.py` and measure acceptance versus draft length.
- Gate G1: acceptance high enough that a draft cycle yields clearly more than one token per fine pass. If not, drop the twin-tokenizer layer and continue with Phases 2 to 4 on a single tokenizer.

### Phase 2: looped core

- [ ] Build a plain baseline (fixed depth) and a looped model with the same compute per token but fewer unique weights.
- [ ] Add input injection and the loop-index signal.
- [ ] Run the reasoning probe versus loop count.
- Gate G2: the looped model is close to the plain model on bits per byte at equal compute, and reasoning accuracy rises with loop count. If it is far worse, try more unique blocks (2 to 4) before giving up.

### Phase 3: static lookup tables

- [ ] Add hashed byte n-gram tables to the input stage.
- [ ] Run the knowledge probe versus table size, and measure bits per byte.
- Gate G3: knowledge recall improves with table size, at roughly unchanged compute, versus a dense baseline of equal total parameters.

### Phase 4: dynamic memory layer

- [ ] Add one product-key memory layer inside the loop.
- [ ] Tune the table learning rate, monitor slot usage.
- Gate G4: gains over Phase 3 on the knowledge probe without hurting reasoning or bits per byte.

### Phase 5: fusion

- [ ] Build the twin model: shared body, coarse and fine embeddings and heads, level signal.
- [ ] Train with the summed loss. Compare against the two separate models from Phase 1 at equal total parameters.
- Gate G5: within about 5% bits per byte of the separate version (starting threshold, adjust), with lower total memory.

### Phase 6: portability proof

- [ ] Export fixed-T graphs to ONNX.
- [ ] Run on the Core Ultra with OpenVINO and with ONNX Runtime on CPU.
- [ ] Quantize to int8 and int4, measure the quality drop and table access cost.
- Gate G6: runs on the iGPU and CPU, with quantization loss acceptable.

### Phase 7: scale-up and distillation (needs budget)

- [ ] Scale the best configuration to 300M to 1B parameters.
- [ ] Distill from an open teacher. Evaluate on public benchmarks against a small baseline of equal always-resident size.

### Phase 8: research track

- [ ] Adaptive loop depth driven by draft rejection signals.
- [ ] Latent (continuous) coarse level instead of discrete coarse tokens.
- [ ] Low-precision native training (BitNet-style).
- [ ] Sampling-correct acceptance rule.
- [ ] External retrieval (database outside the model) as an alternative to in-model tables.

## 11. Risks and open questions

- Too many new pieces: if the fused model underperforms, the phase-by-phase build order is the only way to find which piece failed.
- Looped training instability: many repeats can make gradients explode or vanish. Mitigate with input injection, normalization, and truncated backpropagation.
- Interference in the shared body: coarse and fine views may fight over the same weights. Keep the option of separate small adapters per level.
- Table training: sparse gradients, dead slots, need for a tuned learning rate. Memory layers can hurt if poorly balanced.
- Table latency: random reads from SSD are slow. Tables must fit in RAM, or access must be cached.
- Speed at small scale: tiny models are dominated by software overhead, so measured speedups at 20M parameters may not transfer.
- Shared blind spots: a likelihood check catches typos and awkward phrasing better than wrong facts that both levels believe.
- Knowledge floor: facts have a minimum storage cost. Tables help only if they are large and well used.
- Evaluation traps: wins at small scale that vanish with scale, or comparisons made at unequal parameters or compute.

## 12. Related work to read

- Looping and recurrent depth: Universal Transformers (2018), ALBERT (2019), recurrent-depth latent reasoning (Huginn, 2025), Hierarchical Reasoning Model (2025).
- Memory and lookup: Product-Key Memory (Lample et al. 2019), Memory Layers at Scale (Meta, 2024), hashed n-gram embeddings in Byte Latent Transformer (Meta, 2024), per-layer embeddings in Gemma.
- Knowledge capacity: Physics of Language Models, knowledge capacity scaling laws (Allen-Zhu and Li, 2024).
- Draft and verify: speculative decoding (Leviathan et al. 2023; Chen et al. 2023), Medusa, EAGLE, speculative decoding with different vocabularies.
- Multi-scale text models: Byte Latent Transformer, Large Concept Models.
- Low precision: BitNet b1.58 (2024).
- Possibly relevant 2026 work on n-gram lookup memory in language models (for example from DeepSeek): verify before relying on it.
- Data: TinyStories (Eldan and Li, 2023).

Titles and years are from memory, so verify them on arXiv before citing.

## 13. Next steps

1. Complete Phase 0 and Phase 1 exactly as described in `CONCEPT.md`.
2. Write the synthetic fact dataset generator and the algorithmic task generators early, since every later gate depends on them.
3. Record the G1 result before building anything else.
