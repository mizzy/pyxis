# Pyxis

A from-scratch LLM inference engine in Rust.

Pyxis loads a pre-trained transformer model and runs inference — no
dependency on Candle, llama.cpp, or any other inference library. The
entire transformer pipeline (attention, KV cache, RoPE, sampling) is
implemented from scratch.

Named after [Pyxis](https://en.wikipedia.org/wiki/Pyxis) (the Compass
constellation), part of the ancient Argo Navis ship family.

## Supported Models

- Qwen3-1.7B: 28 transformer layers, 2048 hidden dimensions, ~151K
  vocabulary; CPU and Metal.
- zenz-v3.2-small (GPT-2): 12 layers, 768 hidden dimensions, 6000-token
  vocabulary, 1024-position context; CPU and Metal. Quantized GGUF tensors are
  dequantized to F32 when loaded. Metal requantizes matrices to int8 in blocks
  of 32, keeping matrices whose input width is not divisible by 32 as F32.
  Token and position embeddings stay on the CPU as F32.

## Components

| Component | Description |
|-----------|-------------|
| Safetensors parser | Read model weights from HuggingFace safetensors format |
| GGUF parser | Read model weights from GGUF format, including Q5_K/Q6_K tensors dequantized to F32 at load time |
| Tensor operations | Matrix multiply, softmax, RMSNorm, LayerNorm, RoPE, SiLU, tanh GELU |
| Transformer block | Self-attention + FFN, repeated per layer |
| KV cache | Cache past key/value tensors for efficient autoregressive generation |
| Sampling | Temperature, top-p, repetition penalty |
| Quantization | Qwen3: BF16, int8, int4; GPT-2 on Metal: int8 with 32-element blocks |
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

# zenz GPT-2 GGUF on CPU (zsh or Bash 4.2+ Unicode escapes for a katakana reading)
pyxis /path/to/zenz-v3.2-small.gguf $'\uEE00\u30AD\u30E7\u30A6\uEE01'
pyxis /path/to/zenz-v3.2-small.gguf $'\uEE00\u30AD\u30E7\u30A6\uEE01' --bench

# zenz on Metal (matrices are requantized automatically)
pyxis /path/to/zenz-v3.2-small.gguf $'\uEE00\u30AD\u30E7\u30A6\uEE01' --metal
```

zenz loads its tokenizer from GGUF metadata; no `tokenizer.json` is needed.
Its prompt tags are U+EE02 before optional context, U+EE00 before the katakana
reading, and U+EE01 before the converted output. Keep the last 40 characters of
context, replace ASCII spaces with U+3000, and remove newlines before assembling
the prompt. Generation stops at the model's context length.

The zenz-v3.2-small model is licensed under CC-BY-SA 4.0. Model files are not
distributed in this repository.

## Library use

Pyxis is a 0.1 crate; pin a commit when using it as a library.

```rust
use std::{path::Path, sync::Arc};
use pyxis::model::Model;

let path = Path::new("model.gguf");
let model = Arc::new(Model::load(path, None, false)?);
let mut prompt = model.prompt("日本の首都は")?;
let scores = prompt.score(&["東京", "京都"])?;
```

The prompt's KV cache is reused across candidates and scoring calls; on Metal,
a candidate beyond the allocated headroom recomputes the prompt once to grow the
cache. Scores are summed log-probabilities of each candidate's tokens followed by
the tokenizer's end token, in input order. Text is not normalized or trimmed;
bytes the vocabulary cannot represent are ignored by the tokenizer (for zenz:
ASCII space and newline). Prompt and candidates are tokenized separately. Scoring
prints nothing. Empty text, text producing no tokens, and sequences exceeding the
model's context length return `InvalidInput`. One invalid candidate fails the whole
call.

Pass `true` as the third argument to `Model::load` to use Metal for GPT-2 or Qwen3.
If Metal is unavailable, loading falls back to the CPU. GPT-2 prompt prefill,
decode, and each candidate's batched scoring use one GPU submission per call.

The ignored `zenz_matches_llama_cpp_golden` test accepts `PYXIS_ZENZ_GGUF` and
`PYXIS_ZENZ_GOLDEN` paths. Run it with `cargo test --release --test zenz_golden
-- --ignored --nocapture`; set `PYXIS_ZENZ_METAL=1` to check Metal with the same
acceptance criteria. The summary reports median and 95th-percentile latency per
line for prompt creation plus candidate scoring, including tokenization and
excluding one warm-up call. `PYXIS_ZENZ_GOLDEN_LINES` limits the number of lines.

## Benchmarks

Pyxis (Metal) vs llama.cpp on the same machine and model file.

- Machine: Apple M4 Max, 128 GB, macOS 15.7.9 (24G830)
- Model: `Qwen3-1.7B-Q8_0.gguf` (Q8_0 weights, used as-is by both)
- Pyxis: commit `875bcee`, `cargo build --release`
- llama.cpp: 0.8.0 (build 11960, commit `8642541b2`, Homebrew, ggml 0.28.0)
- Measured: 2026-12-06

Commands (`$P15` is the 15-token prompt `<|im_start|>user\nWhat is 1+1?<|im_end|>\n<|im_start|>assistant\n`;
`$P128` is a 128-token prompt of the same chat form, shown below):

```sh
pyxis Qwen3-1.7B-Q8_0.gguf "$P15"  --bench --bench-tokens 128 --metal
pyxis Qwen3-1.7B-Q8_0.gguf "$P128" --bench --bench-tokens 128 --metal
GGML_METAL_BF16_DISABLE=1 llama-bench -m Qwen3-1.7B-Q8_0.gguf -p 15  -n 128 -ngl 99 -r 1 -o md
GGML_METAL_BF16_DISABLE=1 llama-bench -m Qwen3-1.7B-Q8_0.gguf -p 128 -n 0   -ngl 99 -r 1 -o md
```

Measurement rule: the four commands are run interleaved, 3 rounds, in one session;
the whole session holds the machine's exclusive build slot (nothing else heavy
runs), and each run starts only when the 1-minute load average is below 4.
All runs are shown, none dropped.

Tokens per second (run 1 / run 2 / run 3):

| | Pyxis | llama.cpp |
|---|---|---|
| Prefill, 15 tokens | 1854 / 1835 / 1822 | 1972 / 1898 / 1956 |
| Prefill, 128 tokens | 3447 / 3402 / 3464 | 3615 / 3562 / 3606 |
| Decode, 128 tokens, without sampler | 192.8 / 170.8 / 193.6 | 195.5 / 171.2 / 194.0 |
| Decode, 128 tokens, with sampler | 181.1 / 160.0 / 181.9 | — |

Notes:

- llama-bench does not run a sampler, so only the "without sampler" decode row
  is like-for-like. The "with sampler" row is Pyxis's end-to-end decode
  (temperature, top-p, repetition penalty).
- Decode is measured from the 15-token prompt run on both sides. The decode
  that follows Pyxis's 128-token prompt is left out: it runs at a longer context
  than llama-bench's tg128 (which starts from an empty context), so it is not
  like-for-like.
- `$P128` must be passed with its trailing newline: a plain `"$(cat file)"`
  strips it and gives a 127-token prompt. The runs above use exactly 128 tokens.
- Pyxis's prefill time includes allocating the decode state, KV caches, RoPE
  table and prompt buffers on every prefill call; llama-bench allocates its
  context before its timed region. This was measured at ~1.2 ms of a ~8.3 ms
  prefill at 15 tokens, which accounts for most of the remaining prefill gap.
- Decode in run 2 is lower on both sides (Pyxis 170.8, llama.cpp 171.2) than in
  runs 1 and 3; it is shown as measured.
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
