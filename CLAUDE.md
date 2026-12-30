# CLAUDE.md

## What is Pyxis

A from-scratch LLM inference engine in Rust. No external inference
library dependencies (no Candle, no llama.cpp). The transformer
inference pipeline is implemented entirely from first principles.

## Architecture

`Model` dispatches once at load time: GGUF `general.architecture=gpt2`
selects GPT-2; other models follow the existing Qwen3 path.

The Qwen3 inference pipeline follows the standard transformer flow:

```
Input text
  → Tokenizer (HF `tokenizers` crate)
  → Embedding table lookup
  → Transformer blocks × N layers:
      RMSNorm → Attention (Q/K/V projection, scaled dot-product, output projection)
      → Residual connection
      → RMSNorm → FFN (gate + up → SiLU → down)
      → Residual connection
  → Final RMSNorm
  → Output head (separate weights or tied to token embeddings)
  → Sampling (temperature, top-p, repetition penalty)
  → Output token
  → Repeat (with KV cache)
```

GPT-2 (`src/gpt2.rs`) adds learned position embeddings to token embeddings,
then runs LayerNorm → biased Q/K/V attention → residual, followed by
LayerNorm → biased up projection → tanh GELU → biased down projection → residual.
It ends with LayerNorm and the output head. QKV weights and biases are split at
load time. GPT-2 has no RoPE or Q/K normalization. Its CPU path reuses matmul,
KV cache, and scaled dot-product attention; `src/metal_gpt2.rs` runs the same
pipeline with one GPU submission per prefill, decode, or batched continuation.
Its output head uses `output.weight`.

Matmul dispatch: rayon parallel → NEON SIMD dot product (CPU),
or Metal compute shader with persistent GPU buffers.

## Key Design Decisions

- **CPU + Metal GPU**: CPU path with rayon multi-threaded matmul
  and NEON SIMD dot product. Metal GPU compute shader for matmul
  with persistent GPU buffers for weights. Both Qwen3 and GPT-2 support Metal.
- **Quantization**: Qwen3 supports BF16, int8, and int4 weight
  quantization (self-quantized at load time). GPT-2 on Metal requantizes F32
  matrices to int8 with 32-element blocks, falling back to F32 for input widths
  not divisible by 32. It reuses the existing Q8 mat-vec and mat-mat kernels.
  CPU copies of uploaded weights are dropped; token and position embeddings
  remain on the CPU as F32.
- **Safetensors + GGUF formats**: Model weights can be loaded from
  HuggingFace safetensors files or GGUF format.
- **Tokenizer**: Uses the `tokenizers` crate (HuggingFace) for BPE.
  Not reimplemented — the transformer itself is where the learning
  value is.
  GPT-2 constructs its tokenizer from GGUF metadata; Qwen3 uses `tokenizer.json`.
- **KV cache**: Required for usable autoregressive generation.
  Without it, generation is O(n²) per token.

## Build & Test

```bash
cargo check
cargo nextest run    # or cargo test
cargo clippy -- -D warnings
```

## Target Models

Qwen3-1.7B (28 transformer layers, 2048 hidden dimensions, ~151K
vocabulary), and zenz-v3.2-small (GPT-2: 12 layers, 768 hidden dimensions,
3072 FFN dimensions, 12 attention heads, 6000-token vocabulary, 1024 positions).
GPT-2 uses dequantized F32 GGUF tensors as its CPU reference and requantizes
matrices when loading on Metal. Its generation loops and scoring API respect
the learned position limit. The Prompt API reuses and truncates the Metal KV
cache across candidates and grows it by prefilling again when needed.

The Qwen3 model files are:

```
config.json            # architecture (num_layers, hidden_size, etc.)
tokenizer.json         # BPE vocabulary and merge rules
model.safetensors      # weights (safetensors format)
model.gguf             # weights (GGUF format, alternative)
```

## Safetensors Key Names (Qwen3-1.7B)

```
model.embed_tokens.weight                      # embedding table [151936, 2048]
model.layers.{0..27}.self_attn.q_proj.weight   # Wq per layer
model.layers.{0..27}.self_attn.k_proj.weight   # Wk per layer
model.layers.{0..27}.self_attn.v_proj.weight   # Wv per layer
model.layers.{0..27}.self_attn.o_proj.weight   # output projection per layer
model.layers.{0..27}.mlp.gate_proj.weight      # FFN gate
model.layers.{0..27}.mlp.up_proj.weight        # FFN up
model.layers.{0..27}.mlp.down_proj.weight      # FFN down
model.layers.{0..27}.input_layernorm.weight    # RMSNorm before attention
model.layers.{0..27}.post_attention_layernorm.weight  # RMSNorm before FFN
model.norm.weight                              # final RMSNorm
lm_head.weight                                 # output head (may be tied to embed_tokens)
```

## Git & PR Workflow

- PRs are created as regular (non-draft) PRs unless explicitly told otherwise.

## Code Style

- All written output in English: commit messages, code comments, PR titles, PR descriptions, and GitHub issue content
- No unnecessary abstractions — straightforward, readable math code
