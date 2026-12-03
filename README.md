# Pyxis

A from-scratch LLM inference engine in Rust.

Pyxis loads a pre-trained transformer model and runs inference — no
dependency on Candle, llama.cpp, or any other inference library. The
entire transformer pipeline (attention, KV cache, RoPE, sampling) is
implemented from scratch.

Named after [Pyxis](https://en.wikipedia.org/wiki/Pyxis) (the Compass
constellation), part of the ancient Argo Navis ship family.

## Target Model

Qwen3-1.7B (28 transformer layers, 2048 hidden dimensions, ~151K
vocabulary).

## Components

| Component | Description |
|-----------|-------------|
| Safetensors parser | Read model weights from HuggingFace safetensors format |
| GGUF parser | Read model weights from GGUF format |
| Tensor operations | Matrix multiply, softmax, RMSNorm, RoPE, SiLU |
| Transformer block | Self-attention + FFN, repeated per layer |
| KV cache | Cache past key/value tensors for efficient autoregressive generation |
| Sampling | Temperature, top-p, repetition penalty |
| Quantization | BF16, int8, int4 (self-quantized at load time) |
| Matmul | Rayon multi-threaded with NEON SIMD, or Metal GPU compute shader |

## Usage

```sh
# Basic generation
pyxis /path/to/qwen3-1.7b/ "Hello"

# With int8 quantization
pyxis /path/to/qwen3-1.7b/ "Hello" --quantize

# With int4 quantization
pyxis /path/to/qwen3-1.7b/ "Hello" --quantize-int4

# With Metal GPU acceleration
pyxis /path/to/qwen3-1.7b/ "Hello" --metal

# Benchmark mode
pyxis /path/to/qwen3-1.7b/ "Hello" --bench
```

## Benchmarks

Pyxis (Metal) vs llama.cpp on the same machine and model file.

- Machine: Apple M4 Max, 128 GB, macOS 15.7.9 (24G830)
- Model: `Qwen3-1.7B-Q8_0.gguf` (Q8_0 weights, used as-is by both)
- Pyxis: commit `875bcee`, `cargo build --release`
- llama.cpp: 0.8.0 (build 11960, commit `8642541b2`, Homebrew, ggml 0.28.0)
- Measured: 2026-12-03

Commands (`$P15` is the 15-token prompt `<|im_start|>user\nWhat is 1+1?<|im_end|>\n<|im_start|>assistant\n`;
`$P128` is a 128-token prompt of the same chat form, shown below):

```sh
pyxis Qwen3-1.7B-Q8_0.gguf "$P15"  --bench --bench-tokens 128 --metal
pyxis Qwen3-1.7B-Q8_0.gguf "$P128" --bench --bench-tokens 128 --metal
GGML_METAL_BF16_DISABLE=1 llama-bench -m Qwen3-1.7B-Q8_0.gguf -p 15  -n 128 -ngl 99 -r 1 -o md
GGML_METAL_BF16_DISABLE=1 llama-bench -m Qwen3-1.7B-Q8_0.gguf -p 128 -n 0   -ngl 99 -r 1 -o md
```

Measurement rule: the four commands are run interleaved, 3 rounds, in one session;
each run starts only when the 1-minute load average is below 4 and runs alone
(nothing else heavy on the machine). All runs are shown, none dropped.

Tokens per second (run 1 / run 2 / run 3):

| | Pyxis | llama.cpp |
|---|---|---|
| Prefill, 15 tokens | 1811 / 1811 / 1834 | 1672 / 1827 / 1182 |
| Prefill, 128 tokens | 3408 / 3473 / 3482 | 3584 / 3615 / 3609 |
| Decode, 128 tokens, without sampler | 187.1 / 190.0 / 187.4 | 183.3 / 193.2 / 195.5 |
| Decode, 128 tokens, with sampler | 176.2 / 179.5 / 176.2 | — |

Notes:

- llama-bench does not run a sampler, so only the "without sampler" decode row
  is like-for-like. The "with sampler" row is Pyxis's end-to-end decode
  (temperature, top-p, repetition penalty).
- Decode is measured from the 15-token prompt run on both sides.
- Pyxis's prefill time includes allocating the decode state, KV caches, RoPE
  table and prompt buffers on every prefill call; llama-bench allocates its
  context before its timed region. This was measured at ~1.2 ms of a ~8.3 ms
  prefill at 15 tokens, which accounts for most of the remaining prefill gap.
- The llama.cpp pp15 values in runs 1 and 3 (1672, 1182) are well below its
  other runs (1787–1910 in earlier sessions on this machine); they are shown as measured.
- Speed changes are held to an output tolerance: `tests/output_tolerance.rs`
  (`metal_logits_stay_within_noise_envelope_of_cpu_reference`, run with
  `cargo test --release --test output_tolerance -- --ignored`) requires the Metal
  logits to stay within D = 4.067421e-4 (max |Δlogit|) of the CPU reference over
  128 generated positions.

To update: re-run the commands above under the same rule and replace the table,
the Pyxis commit and the date.

<details>
<summary>128-token prompt</summary>

```text
<|im_start|>user
Photosynthesis is the process by which green plants, algae and some bacteria convert light energy into chemical energy. During this process, carbon dioxide and water are combined to form glucose and oxygen, using the energy of sunlight captured by chlorophyll in the chloroplasts. The light-dependent reactions take place in the thylakoid membranes and produce ATP and NADPH, which are then used by the Calvin cycle in the stroma to fix carbon into sugars. This process is the foundation of nearly every food chain on Earth and the main source of the oxygen in our atmosphere. Please summarize it very briefly<|im_end|>
<|im_start|>assistant
```

</details>

## License

MIT
