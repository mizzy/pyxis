use crate::attention::Attention;
use crate::embedding::Embedding;
use crate::ffn::Ffn;
use crate::gguf::GgufFile;
use crate::gpt2::{Gpt2, Gpt2Block, LayerNorm, split_qkv};
use crate::kv_cache::KvCache;
#[cfg(target_os = "macos")]
use crate::metal_forward::{MetalDecodeState, MetalForward};
use crate::output_head::OutputHead;
use crate::rmsnorm::RmsNorm;
use crate::safetensors::TensorStore;
use crate::sampler::Sampler;
use crate::tokenizer::PyxisTokenizer;
use crate::transformer::{Transformer, TransformerBlock};
use crate::weights::Weights;
use serde::Deserialize;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::time::Instant;

const INT4_BLOCK_SIZE: usize = 32;

pub struct BenchmarkResult {
    pub load_time_ms: f64,
    /// The untimed warm-up prefill: the first GPU submission after loading.
    pub warmup_prefill_time_ms: f64,
    pub prefill_tokens: usize,
    pub prefill_time_ms: f64,
    pub prefill_tokens_per_sec: f64,
    pub decode_tokens: usize,
    pub decode_time_ms: f64,
    pub decode_tokens_per_sec: f64,
    /// Part of decode_time_ms spent in the sampler (llama-bench has no sampler).
    pub sampler_time_ms: f64,
}

impl BenchmarkResult {
    pub fn display(&self) {
        eprintln!("=== Pyxis Benchmark ===");
        eprintln!("Model load:  {:.0} ms", self.load_time_ms);
        eprintln!(
            "Warm-up:     {} tokens in {:.0} ms (first prefill, not timed below)",
            self.prefill_tokens, self.warmup_prefill_time_ms
        );
        eprintln!(
            "Prefill:     {} tokens in {:.0} ms ({:.2} tokens/s)",
            self.prefill_tokens, self.prefill_time_ms, self.prefill_tokens_per_sec
        );
        eprintln!(
            "Decode:      {} tokens in {:.0} ms ({:.2} tokens/s)",
            self.decode_tokens, self.decode_time_ms, self.decode_tokens_per_sec
        );
        let without_sampler_ms = self.decode_time_ms - self.sampler_time_ms;
        eprintln!(
            "Decode w/o sampler: {} tokens in {:.0} ms ({:.2} tokens/s)",
            self.decode_tokens,
            without_sampler_ms,
            tokens_per_second(self.decode_tokens, without_sampler_ms)
        );
        eprintln!(
            "Total:       {:.0} ms",
            self.load_time_ms + self.prefill_time_ms + self.decode_time_ms
        );
    }
}

pub struct Model {
    tokenizer: PyxisTokenizer,
    embedding: Embedding,
    network: Network,
    output_head: OutputHead,
    #[cfg(target_os = "macos")]
    metal_forward: Option<MetalForward>,
    sampler: Sampler,
    hidden_dim: usize,
    num_layers: usize,
    kv_dim: usize,
    context_length: Option<usize>,
}

enum Network {
    Qwen3(Transformer),
    Gpt2(Gpt2),
}

impl Network {
    fn forward(&self, x: &mut [f32], seq_len: usize, start_pos: usize, cache: &mut KvCache) {
        match self {
            Self::Qwen3(transformer) => transformer.forward(x, seq_len, start_pos, cache),
            Self::Gpt2(gpt2) => gpt2.forward(x, seq_len, start_pos, cache),
        }
    }
}

#[derive(Deserialize)]
struct ModelConfig {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    vocab_size: usize,
    tie_word_embeddings: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quantization {
    Int8,
    Int4,
}

enum DecodeCache {
    Cpu(KvCache),
    #[cfg(target_os = "macos")]
    Metal(MetalDecodeState),
}

impl Model {
    pub fn load(model_path: &Path, quantize: Option<&str>, use_metal: bool) -> io::Result<Self> {
        let quantization = quantize.map(parse_quantization).transpose()?;
        let (tokenizer, config, tensor_store) = if is_gguf_path(model_path) {
            let gguf = GgufFile::parse(model_path)?;
            if gguf.get_str("general.architecture") == Some("gpt2") {
                return Self::load_gpt2(gguf, quantization, use_metal);
            }
            load_gguf_inputs(model_path, gguf)?
        } else {
            (
                PyxisTokenizer::load(&model_path.join("tokenizer.json"))?,
                read_config(&model_path.join("config.json"))?,
                TensorStore::load(model_path)?,
            )
        };
        let prepare_weights =
            |weights: Weights, out_features: usize, in_features: usize| match quantization {
                Some(quantization) => maybe_metal_weights(
                    quantize_weights(weights, out_features, in_features, quantization),
                    use_metal,
                    in_features,
                ),
                None => maybe_metal_weights(weights, use_metal, in_features),
            };

        let embed_tokens_weight = tensor_store.tensor_f32("model.embed_tokens.weight")?;
        let embedding = Embedding::new(
            embed_tokens_weight.clone(),
            config.vocab_size,
            config.hidden_size,
        );

        let mut blocks = Vec::with_capacity(config.num_hidden_layers);
        for layer_idx in 0..config.num_hidden_layers {
            let input_norm = RmsNorm::new(
                tensor_store
                    .tensor_f32(&format!("model.layers.{layer_idx}.input_layernorm.weight"))?,
                config.rms_norm_eps,
            );
            let q_norm_name = format!("model.layers.{layer_idx}.self_attn.q_norm.weight");
            let k_norm_name = format!("model.layers.{layer_idx}.self_attn.k_norm.weight");
            let q_norm = if tensor_store.has_tensor(&q_norm_name) {
                Some(RmsNorm::new(
                    tensor_store.tensor_f32(&q_norm_name)?,
                    config.rms_norm_eps,
                ))
            } else {
                None
            };
            let k_norm = if tensor_store.has_tensor(&k_norm_name) {
                Some(RmsNorm::new(
                    tensor_store.tensor_f32(&k_norm_name)?,
                    config.rms_norm_eps,
                ))
            } else {
                None
            };
            let q_dim = config.num_attention_heads * config.head_dim;
            let kv_dim = config.num_key_value_heads * config.head_dim;
            let attention = Attention::new(
                prepare_weights(
                    tensor_store.tensor_weights(&format!(
                        "model.layers.{layer_idx}.self_attn.q_proj.weight"
                    ))?,
                    q_dim,
                    config.hidden_size,
                ),
                prepare_weights(
                    tensor_store.tensor_weights(&format!(
                        "model.layers.{layer_idx}.self_attn.k_proj.weight"
                    ))?,
                    kv_dim,
                    config.hidden_size,
                ),
                prepare_weights(
                    tensor_store.tensor_weights(&format!(
                        "model.layers.{layer_idx}.self_attn.v_proj.weight"
                    ))?,
                    kv_dim,
                    config.hidden_size,
                ),
                prepare_weights(
                    tensor_store.tensor_weights(&format!(
                        "model.layers.{layer_idx}.self_attn.o_proj.weight"
                    ))?,
                    config.hidden_size,
                    q_dim,
                ),
                q_norm,
                k_norm,
                config.hidden_size,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                config.rope_theta,
            );
            let post_attn_norm = RmsNorm::new(
                tensor_store.tensor_f32(&format!(
                    "model.layers.{layer_idx}.post_attention_layernorm.weight"
                ))?,
                config.rms_norm_eps,
            );
            let ffn = Ffn::new(
                prepare_weights(
                    tensor_store.tensor_weights(&format!(
                        "model.layers.{layer_idx}.mlp.gate_proj.weight"
                    ))?,
                    config.intermediate_size,
                    config.hidden_size,
                ),
                prepare_weights(
                    tensor_store
                        .tensor_weights(&format!("model.layers.{layer_idx}.mlp.up_proj.weight"))?,
                    config.intermediate_size,
                    config.hidden_size,
                ),
                prepare_weights(
                    tensor_store.tensor_weights(&format!(
                        "model.layers.{layer_idx}.mlp.down_proj.weight"
                    ))?,
                    config.hidden_size,
                    config.intermediate_size,
                ),
                config.hidden_size,
                config.intermediate_size,
            );

            blocks.push(TransformerBlock::new(
                input_norm,
                attention,
                post_attn_norm,
                ffn,
            ));
        }

        let final_norm = RmsNorm::new(
            tensor_store.tensor_f32("model.norm.weight")?,
            config.rms_norm_eps,
        );
        let transformer = Transformer::new(blocks, final_norm, config.hidden_size);
        let output_weight = if config.tie_word_embeddings {
            // A GGUF Q8_0 embedding table is the exact source of the F32 copy: each f32 is
            // q * d with an 8-bit q and an f16 d, which f32 holds without rounding. The Metal
            // head reads the Q8 table directly (same weight values; only the order of
            // operations differs). The CPU path, the reference, keeps the F32 head.
            let native_q8 = if use_metal && quantization.is_none() {
                match tensor_store.tensor_weights("model.embed_tokens.weight")? {
                    q8 @ Weights::Int8 { .. } => Some(q8),
                    _ => None,
                }
            } else {
                None
            };
            native_q8.unwrap_or(Weights::F32(embed_tokens_weight))
        } else {
            tensor_store.tensor_weights("lm_head.weight")?
        };
        let output_weight = prepare_weights(output_weight, config.vocab_size, config.hidden_size);
        let output_head = OutputHead::new(output_weight, config.vocab_size, config.hidden_size);
        let sampler = Sampler::new(0.7, 0.9, 1.2);
        #[cfg(target_os = "macos")]
        let metal_forward = if use_metal && let Some(metal) = crate::matmul::get_metal_ref() {
            MetalForward::new(metal, &transformer, &output_head).map_err(io::Error::other)?
        } else {
            None
        };

        Ok(Self {
            tokenizer,
            embedding,
            network: Network::Qwen3(transformer),
            output_head,
            #[cfg(target_os = "macos")]
            metal_forward,
            sampler,
            hidden_dim: config.hidden_size,
            num_layers: config.num_hidden_layers,
            kv_dim: config.num_key_value_heads * config.head_dim,
            context_length: None,
        })
    }

    fn load_gpt2(
        gguf: GgufFile,
        quantization: Option<Quantization>,
        use_metal: bool,
    ) -> io::Result<Self> {
        if use_metal {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "GPT-2 on Metal is not supported yet",
            ));
        }
        let hidden = gguf_required_u32(&gguf, "gpt2", "embedding_length")? as usize;
        let num_layers = gguf_required_u32(&gguf, "gpt2", "block_count")? as usize;
        let num_heads = gguf_required_u32(&gguf, "gpt2", "attention.head_count")? as usize;
        let intermediate = gguf_required_u32(&gguf, "gpt2", "feed_forward_length")? as usize;
        let context_length = gguf_required_u32(&gguf, "gpt2", "context_length")? as usize;
        let eps = gguf_required_f32(&gguf, "gpt2", "attention.layer_norm_epsilon")?;
        if hidden == 0
            || num_layers == 0
            || num_heads == 0
            || intermediate == 0
            || context_length == 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GPT-2 dimensions and attention head count must be greater than zero",
            ));
        }
        if !hidden.is_multiple_of(num_heads) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GPT-2 hidden size must be divisible by attention head count",
            ));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GPT-2 layer norm epsilon must be finite and greater than zero",
            ));
        }
        let vocab_size = gguf
            .tensor_info("token_embd.weight")
            .and_then(|tensor| tensor.dims.get(1))
            .copied()
            .and_then(|size| usize::try_from(size).ok())
            .filter(|&size| size > 0)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "GPT-2 token_embd.weight must have a nonzero vocabulary dimension",
                )
            })?;
        let tokenizer = PyxisTokenizer::from_gguf(&gguf)?;
        if !matches!(gguf.metadata.get("tokenizer.ggml.tokens"),
            Some(crate::gguf::GgufValue::Array(tokens)) if tokens.len() == vocab_size)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GPT-2 token_embd.weight vocabulary size must match tokenizer.ggml.tokens",
            ));
        }
        let prepare_weights = |values: Vec<f32>, out_features, in_features| {
            let weights = Weights::F32(values);
            match quantization {
                Some(mode) => quantize_weights(weights, out_features, in_features, mode),
                None => weights,
            }
        };
        let token_embedding = gpt2_tensor(&gguf, "token_embd.weight", &[hidden, vocab_size])?;
        let position_embedding =
            gpt2_tensor(&gguf, "position_embd.weight", &[hidden, context_length])?;
        let load_norm = |name: &str| -> io::Result<LayerNorm> {
            Ok(LayerNorm::new(
                gpt2_tensor(&gguf, &format!("{name}.weight"), &[hidden])?,
                gpt2_tensor(&gguf, &format!("{name}.bias"), &[hidden])?,
                eps,
            ))
        };
        let mut blocks = Vec::new();
        let qkv_dim = hidden.checked_mul(3).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "GPT-2 QKV dimension overflow")
        })?;
        for layer in 0..num_layers {
            let prefix = format!("blk.{layer}");
            let qkv_weight = gpt2_tensor(
                &gguf,
                &format!("{prefix}.attn_qkv.weight"),
                &[hidden, qkv_dim],
            )?;
            let qkv_bias = gpt2_tensor(&gguf, &format!("{prefix}.attn_qkv.bias"), &[qkv_dim])?;
            let qkv = split_qkv(&qkv_weight, &qkv_bias, hidden)
                .map(|(weight, bias)| (prepare_weights(weight, hidden, hidden), bias));
            blocks.push(Gpt2Block {
                attn_norm: load_norm(&format!("{prefix}.attn_norm"))?,
                qkv,
                attn_output: prepare_weights(
                    gpt2_tensor(
                        &gguf,
                        &format!("{prefix}.attn_output.weight"),
                        &[hidden, hidden],
                    )?,
                    hidden,
                    hidden,
                ),
                attn_output_bias: gpt2_tensor(
                    &gguf,
                    &format!("{prefix}.attn_output.bias"),
                    &[hidden],
                )?,
                ffn_norm: load_norm(&format!("{prefix}.ffn_norm"))?,
                ffn_up: prepare_weights(
                    gpt2_tensor(
                        &gguf,
                        &format!("{prefix}.ffn_up.weight"),
                        &[hidden, intermediate],
                    )?,
                    intermediate,
                    hidden,
                ),
                ffn_up_bias: gpt2_tensor(&gguf, &format!("{prefix}.ffn_up.bias"), &[intermediate])?,
                ffn_down: prepare_weights(
                    gpt2_tensor(
                        &gguf,
                        &format!("{prefix}.ffn_down.weight"),
                        &[intermediate, hidden],
                    )?,
                    hidden,
                    intermediate,
                ),
                ffn_down_bias: gpt2_tensor(&gguf, &format!("{prefix}.ffn_down.bias"), &[hidden])?,
                hidden_dim: hidden,
                intermediate_size: intermediate,
                num_heads,
            });
        }
        let network = Gpt2 {
            position_embedding,
            blocks,
            final_norm: load_norm("output_norm")?,
            hidden_dim: hidden,
            context_length,
        };
        let output_weight = if gguf.tensor_info("output.weight").is_some() {
            gpt2_tensor(&gguf, "output.weight", &[hidden, vocab_size])?
        } else {
            token_embedding.clone()
        };
        Ok(Self {
            tokenizer,
            embedding: Embedding::new(token_embedding, vocab_size, hidden),
            network: Network::Gpt2(network),
            output_head: OutputHead::new(
                prepare_weights(output_weight, vocab_size, hidden),
                vocab_size,
                hidden,
            ),
            #[cfg(target_os = "macos")]
            metal_forward: None,
            sampler: Sampler::new(0.7, 0.9, 1.2),
            hidden_dim: hidden,
            num_layers,
            kv_dim: hidden,
            context_length: Some(context_length),
        })
    }

    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new(self.num_layers, self.kv_dim)
    }

    fn decode_step(&self, token_id: u32, start_pos: usize, cache: &mut DecodeCache) -> Vec<f32> {
        let embedding = self.embedding.lookup(token_id as usize);
        match cache {
            DecodeCache::Cpu(cache) => {
                let mut x = embedding.to_vec();
                self.network.forward(&mut x, 1, start_pos, cache);
                self.output_head.logits(&x)
            }
            #[cfg(target_os = "macos")]
            DecodeCache::Metal(state) => {
                assert_eq!(state.len(), start_pos);
                let Network::Qwen3(transformer) = &self.network else {
                    unreachable!("Metal decode requires the Qwen3 network");
                };
                self.metal_forward
                    .as_ref()
                    .expect("Metal decode state requires Metal forward")
                    .decode(transformer, &self.output_head, state, embedding)
            }
        }
    }

    /// Runs the prompt and returns a cache with room for `max_tokens` more positions,
    /// plus the logits for the token after the prompt.
    fn prefill(&self, token_ids: &[u32], max_tokens: usize) -> (DecodeCache, Vec<f32>) {
        assert!(!token_ids.is_empty());
        let seq_len = token_ids.len();
        let mut x = Vec::with_capacity(seq_len * self.hidden_dim);
        for token_id in token_ids {
            x.extend_from_slice(self.embedding.lookup(*token_id as usize));
        }
        #[cfg(target_os = "macos")]
        if let (Some(forward), Network::Qwen3(transformer)) = (&self.metal_forward, &self.network) {
            let capacity = seq_len
                .checked_add(max_tokens)
                .expect("Metal decode capacity overflow: prompt length + max tokens");
            let (state, logits) = forward.prefill(transformer, &self.output_head, &x, capacity);
            return (DecodeCache::Metal(state), logits);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = max_tokens;
        let mut kv_cache = self.new_kv_cache();
        self.network.forward(&mut x, seq_len, 0, &mut kv_cache);
        let decode_cache = DecodeCache::Cpu(kv_cache);
        let last_start = (seq_len - 1) * self.hidden_dim;
        let logits = self
            .output_head
            .logits(&x[last_start..last_start + self.hidden_dim]);
        (decode_cache, logits)
    }

    /// Returns the logits that predict each of `forced`, feeding `forced` itself
    /// (teacher forcing). Without `forced`, greedily decodes `num_tokens` tokens, EOS
    /// included, and returns them with their logits.
    fn logits_along(
        &self,
        prompt: &str,
        num_tokens: usize,
        forced: Option<&[u32]>,
    ) -> (Vec<u32>, Vec<Vec<f32>>) {
        let prompt_ids = self.tokenizer.encode(prompt);
        let num_tokens = self.generation_limit(prompt_ids.len(), num_tokens);
        if self.context_length.is_some() && num_tokens == 0 {
            return (Vec::new(), Vec::new());
        }
        let (mut cache, mut logits) = self.prefill(&prompt_ids, num_tokens);
        let mut tokens = Vec::with_capacity(num_tokens);
        let mut all_logits = Vec::with_capacity(num_tokens);
        for index in 0..num_tokens {
            let token = match forced {
                Some(forced) => forced[index],
                None => crate::output_head::argmax(&logits) as u32,
            };
            tokens.push(token);
            let next = (index + 1 < num_tokens)
                .then(|| self.decode_step(token, prompt_ids.len() + index, &mut cache));
            all_logits.push(std::mem::replace(&mut logits, next.unwrap_or_default()));
        }
        (tokens, all_logits)
    }

    /// Greedy decoding that does not stop at EOS, with the logits behind each choice.
    pub fn greedy_with_logits(&self, prompt: &str, num_tokens: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
        self.logits_along(prompt, num_tokens, None)
    }

    /// The logits predicting each token of `tokens` when `tokens` follow `prompt`.
    pub fn teacher_forced_logits(&self, prompt: &str, tokens: &[u32]) -> Vec<Vec<f32>> {
        self.logits_along(prompt, tokens.len(), Some(tokens)).1
    }

    /// Generates token IDs using greedy decoding, excluding EOS.
    pub fn greedy_token_ids(&self, prompt: &str, max_tokens: usize) -> Vec<u32> {
        let mut token_ids = self.tokenizer.encode(prompt);
        let max_tokens = self.generation_limit(token_ids.len(), max_tokens);
        let mut generated_token_ids = Vec::new();

        if token_ids.is_empty() || max_tokens == 0 {
            return generated_token_ids;
        }

        let (mut decode_cache, logits) = self.prefill(&token_ids, max_tokens);
        let mut next_token_id = crate::output_head::argmax(&logits) as u32;

        for _ in 0..max_tokens {
            if next_token_id == self.tokenizer.eos_token_id() {
                break;
            }

            generated_token_ids.push(next_token_id);
            token_ids.push(next_token_id);

            let start_pos = token_ids.len() - 1;
            let logits = self.decode_step(next_token_id, start_pos, &mut decode_cache);
            next_token_id = crate::output_head::argmax(&logits) as u32;
        }

        generated_token_ids
    }

    pub fn generate(&self, prompt: &str, max_tokens: usize) -> String {
        let mut token_ids = self.tokenizer.encode(prompt);
        let max_tokens = self.generation_limit(token_ids.len(), max_tokens);
        let mut generated_token_ids = Vec::new();

        if token_ids.is_empty() || max_tokens == 0 {
            return String::new();
        }

        let (mut decode_cache, mut logits) = self.prefill(&token_ids, max_tokens);
        let mut next_token_id = self.sampler.sample(&mut logits, &token_ids) as u32;

        for _ in 0..max_tokens {
            if next_token_id == self.tokenizer.eos_token_id() {
                break;
            }

            print!("{}", self.tokenizer.decode(&[next_token_id]));
            io::stdout().flush().expect("flush stdout");

            generated_token_ids.push(next_token_id);
            token_ids.push(next_token_id);

            let start_pos = token_ids.len() - 1;
            let mut logits = self.decode_step(next_token_id, start_pos, &mut decode_cache);
            next_token_id = self.sampler.sample(&mut logits, &token_ids) as u32;
        }

        self.tokenizer.decode(&generated_token_ids)
    }

    pub fn benchmark(&self, prompt: &str, max_tokens: usize) -> BenchmarkResult {
        let mut token_ids = self.tokenizer.encode(prompt);
        let max_tokens = self.generation_limit(token_ids.len(), max_tokens);
        if token_ids.is_empty()
            || self
                .context_length
                .is_some_and(|limit| token_ids.len() > limit)
        {
            return BenchmarkResult {
                load_time_ms: 0.0,
                warmup_prefill_time_ms: 0.0,
                prefill_tokens: 0,
                prefill_time_ms: 0.0,
                prefill_tokens_per_sec: 0.0,
                decode_tokens: 0,
                decode_time_ms: 0.0,
                decode_tokens_per_sec: 0.0,
                sampler_time_ms: 0.0,
            };
        }

        let seq_len = token_ids.len();

        // Untimed warm-up, as llama-bench does: one prefill and one decode step. The first GPU
        // submission after loading pays a one-time cost. The sampler is not used, so the
        // timed run below generates exactly what it would without the warm-up.
        let warmup_start = Instant::now();
        let (mut warmup_cache, warmup_logits) = self.prefill(&token_ids, 1);
        let warmup_prefill_time_ms = elapsed_ms(warmup_start);
        if max_tokens > 0 {
            let token = crate::output_head::argmax(&warmup_logits) as u32;
            self.decode_step(token, seq_len, &mut warmup_cache);
        }

        // Prefill ends with the first logits and a decode-ready cache.
        let prefill_start = Instant::now();
        let (mut decode_cache, mut logits) = self.prefill(&token_ids, max_tokens);
        let prefill_time_ms = elapsed_ms(prefill_start);

        let mut decode_tokens = 0;
        let mut decode_time_ms = 0.0;
        let mut sampler_time_ms = 0.0;

        if max_tokens > 0 {
            let decode_start = Instant::now();
            let sampler_start = Instant::now();
            let mut next_token_id = self.sampler.sample(&mut logits, &token_ids) as u32;
            sampler_time_ms += elapsed_ms(sampler_start);

            for _ in 0..max_tokens {
                if next_token_id == self.tokenizer.eos_token_id() {
                    break;
                }

                decode_tokens += 1;
                token_ids.push(next_token_id);

                let start_pos = token_ids.len() - 1;
                let mut logits = self.decode_step(next_token_id, start_pos, &mut decode_cache);
                let sampler_start = Instant::now();
                next_token_id = self.sampler.sample(&mut logits, &token_ids) as u32;
                sampler_time_ms += elapsed_ms(sampler_start);
            }

            decode_time_ms = elapsed_ms(decode_start);
        }

        BenchmarkResult {
            load_time_ms: 0.0,
            warmup_prefill_time_ms,
            prefill_tokens: seq_len,
            prefill_time_ms,
            prefill_tokens_per_sec: tokens_per_second(seq_len, prefill_time_ms),
            decode_tokens,
            decode_time_ms,
            decode_tokens_per_sec: tokens_per_second(decode_tokens, decode_time_ms),
            sampler_time_ms,
        }
    }

    fn generation_limit(&self, prompt_len: usize, requested: usize) -> usize {
        self.context_length.map_or(requested, |limit| {
            if prompt_len == 0 {
                0
            } else {
                requested.min(limit.saturating_sub(prompt_len))
            }
        })
    }
}

fn gpt2_tensor(gguf: &GgufFile, name: &str, dims: &[usize]) -> io::Result<Vec<f32>> {
    let invalid = |message: String| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("GPT-2 tensor {name}: {message}"),
        )
    };
    let tensor = gguf
        .tensor_info(name)
        .ok_or_else(|| invalid("missing required tensor".to_owned()))?;
    if tensor.dims.len() != dims.len()
        || tensor
            .dims
            .iter()
            .zip(dims)
            .any(|(&actual, &expected)| actual != expected as u64)
    {
        return Err(invalid(format!(
            "expected dimensions {dims:?}, got {:?}",
            tensor.dims
        )));
    }
    let expected = dims
        .iter()
        .try_fold(1usize, |length, &dim| length.checked_mul(dim))
        .ok_or_else(|| invalid("element count overflow".to_owned()))?;
    let values = gguf
        .tensor_f32(name)
        .map_err(|error| invalid(error.to_string()))?;
    if values.len() != expected {
        return Err(invalid(format!(
            "expected {expected} elements, got {}",
            values.len()
        )));
    }
    Ok(values)
}

fn maybe_metal_weights(weights: Weights, use_metal: bool, in_features: usize) -> Weights {
    #[cfg(target_os = "macos")]
    {
        if use_metal && let Some(metal) = crate::matmul::get_metal_ref() {
            return weights.to_metal(metal, in_features);
        }
    }

    #[cfg(not(target_os = "macos"))]
    let _ = (use_metal, in_features);

    weights
}

fn read_config(path: &Path) -> io::Result<ModelConfig> {
    let json = fs::read_to_string(path)?;
    serde_json::from_str(&json).map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
}

fn load_gguf_inputs(
    path: &Path,
    gguf: GgufFile,
) -> io::Result<(PyxisTokenizer, ModelConfig, TensorStore)> {
    let config = config_from_gguf(&gguf)?;
    let tokenizer_path = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join("tokenizer.json");

    if !tokenizer_path.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "tokenizer.json not found next to GGUF file: {}. GGUF tokenizer extraction is not supported yet",
                tokenizer_path.display()
            ),
        ));
    }

    let tokenizer = PyxisTokenizer::load(&tokenizer_path)?;
    Ok((tokenizer, config, TensorStore::Gguf(gguf)))
}

fn config_from_gguf(gguf: &GgufFile) -> io::Result<ModelConfig> {
    let arch = gguf.get_str("general.architecture").unwrap_or("llama");
    let hidden_size = gguf_required_u32(gguf, arch, "embedding_length")? as usize;
    let num_hidden_layers = gguf_required_u32(gguf, arch, "block_count")? as usize;
    let num_attention_heads = gguf_required_u32(gguf, arch, "attention.head_count")? as usize;
    let num_key_value_heads = gguf_required_u32(gguf, arch, "attention.head_count_kv")? as usize;
    let intermediate_size = gguf_required_u32(gguf, arch, "feed_forward_length")? as usize;
    let rms_norm_eps = gguf_required_f32(gguf, arch, "attention.layer_norm_rms_epsilon")?;
    let rope_theta = gguf_required_f32(gguf, arch, "rope.freq_base")?;

    if num_attention_heads == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF attention head count must be greater than zero",
        ));
    }

    let head_dim = gguf
        .get_u32(&format!("{arch}.attention.key_length"))
        .map(|value| value as usize)
        .unwrap_or(hidden_size / num_attention_heads);

    let token_embd = gguf.tensor_info("token_embd.weight").ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF token_embd.weight tensor is required to infer vocab size",
        )
    })?;
    let vocab_size = token_embd.dims.get(1).copied().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF token_embd.weight must have at least two dimensions",
        )
    })?;
    let vocab_size = usize::try_from(vocab_size).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "GGUF vocab size does not fit in usize",
        )
    })?;

    Ok(ModelConfig {
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        intermediate_size,
        rms_norm_eps,
        rope_theta,
        vocab_size,
        tie_word_embeddings: gguf.tensor_info("output.weight").is_none(),
    })
}

fn gguf_required_u32(gguf: &GgufFile, arch: &str, suffix: &str) -> io::Result<u32> {
    let key = format!("{arch}.{suffix}");
    gguf.get_u32(&key).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing GGUF key: {key}"),
        )
    })
}

fn gguf_required_f32(gguf: &GgufFile, arch: &str, suffix: &str) -> io::Result<f32> {
    let key = format!("{arch}.{suffix}");
    gguf.get_f32(&key).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("missing GGUF key: {key}"),
        )
    })
}

pub fn is_gguf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

fn parse_quantization(value: &str) -> io::Result<Quantization> {
    match value {
        "int8" => Ok(Quantization::Int8),
        "int4" => Ok(Quantization::Int4),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unsupported quantization mode: {value}"),
        )),
    }
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn tokens_per_second(tokens: usize, elapsed_ms: f64) -> f64 {
    if elapsed_ms == 0.0 {
        0.0
    } else {
        tokens as f64 / (elapsed_ms / 1000.0)
    }
}

fn quantize_weights(
    weights: Weights,
    out_features: usize,
    in_features: usize,
    quantization: Quantization,
) -> Weights {
    assert_eq!(weights.len(), out_features * in_features);

    if matches!(
        (&weights, quantization),
        (Weights::Int8 { .. }, Quantization::Int8) | (Weights::Int4 { .. }, Quantization::Int4)
    ) {
        return weights;
    }

    let f32_values = dequantize_weights(weights);
    quantize_f32_values(&f32_values, out_features, in_features, quantization)
}

fn quantize_f32_values(
    values: &[f32],
    _out_features: usize,
    in_features: usize,
    quantization: Quantization,
) -> Weights {
    match quantization {
        Quantization::Int8 => Weights::quantize_int8(values, in_features),
        Quantization::Int4 => Weights::quantize_int4(values, INT4_BLOCK_SIZE),
    }
}

fn dequantize_weights(weights: Weights) -> Vec<f32> {
    match weights {
        Weights::F32(values) => values,
        Weights::Bf16(values) => values
            .into_iter()
            .map(|value| f32::from_bits((value as u32) << 16))
            .collect(),
        Weights::Int8 {
            data,
            scales,
            block_size,
            ..
        } => data
            .into_iter()
            .enumerate()
            .map(|(index, value)| value as f32 * scales[index / block_size])
            .collect(),
        Weights::Int4 {
            data,
            scales,
            block_size,
            num_elements,
        } => (0..num_elements)
            .map(|index| {
                let byte = data[index / 2];
                let nibble = if index.is_multiple_of(2) {
                    byte & 0x0f
                } else {
                    (byte >> 4) & 0x0f
                };
                (nibble as f32 - 8.0) * scales[index / block_size]
            })
            .collect(),
        #[cfg(target_os = "macos")]
        Weights::MetalF32 { .. } => panic!("cannot dequantize MetalF32 weights"),
        #[cfg(target_os = "macos")]
        Weights::MetalBf16 { .. } => panic!("cannot dequantize MetalBf16 weights"),
        #[cfg(target_os = "macos")]
        Weights::MetalInt8 { .. } => panic!("cannot dequantize MetalInt8 weights"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_config_deserializes() {
        let config = serde_json::from_str::<ModelConfig>(
            r#"{
                "hidden_size": 2048,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 6144,
                "rms_norm_eps": 0.000001,
                "rope_theta": 1000000.0,
                "vocab_size": 151936,
                "tie_word_embeddings": true
            }"#,
        )
        .unwrap();

        assert_eq!(config.hidden_size, 2048);
        assert_eq!(config.num_hidden_layers, 28);
        assert_eq!(config.num_attention_heads, 16);
        assert_eq!(config.num_key_value_heads, 8);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.intermediate_size, 6144);
        assert_eq!(config.rms_norm_eps, 1e-6);
        assert_eq!(config.rope_theta, 1_000_000.0);
        assert_eq!(config.vocab_size, 151_936);
        assert!(config.tie_word_embeddings);
    }

    #[test]
    fn benchmark_result_has_positive_values() {
        let result = BenchmarkResult {
            load_time_ms: 10.0,
            warmup_prefill_time_ms: 40.0,
            prefill_tokens: 5,
            prefill_time_ms: 20.0,
            prefill_tokens_per_sec: 250.0,
            decode_tokens: 7,
            decode_time_ms: 30.0,
            decode_tokens_per_sec: 233.33,
            sampler_time_ms: 5.0,
        };

        assert_eq!(result.load_time_ms, 10.0);
        assert_eq!(result.prefill_tokens, 5);
        assert_eq!(result.prefill_time_ms, 20.0);
        assert_eq!(result.prefill_tokens_per_sec, 250.0);
        assert_eq!(result.decode_tokens, 7);
        assert_eq!(result.decode_time_ms, 30.0);
        assert_eq!(result.decode_tokens_per_sec, 233.33);
    }

    #[test]
    fn quantize_weights_quantizes_f32_weights() {
        let weights = quantize_weights(
            Weights::F32(vec![1.0, -2.0, 0.0, 4.0]),
            2,
            2,
            Quantization::Int8,
        );
        let Weights::Int8 {
            data,
            scales,
            block_size,
            num_elements,
        } = weights
        else {
            panic!("expected int8 weights");
        };

        assert_eq!(data.len(), 4);
        assert_eq!(scales.len(), 2);
        assert_eq!(block_size, 2);
        assert_eq!(num_elements, 4);
        assert!((scales[0] - 2.0 / 127.0).abs() < f32::EPSILON);
        assert!((scales[1] - 4.0 / 127.0).abs() < f32::EPSILON);
    }

    #[test]
    fn quantize_weights_quantizes_bf16_weights() {
        let bf16_values = vec![
            (1.5_f32.to_bits() >> 16) as u16,
            ((-2.0_f32).to_bits() >> 16) as u16,
        ];
        let weights = quantize_weights(Weights::Bf16(bf16_values), 1, 2, Quantization::Int8);
        let Weights::Int8 {
            data,
            scales,
            block_size,
            num_elements,
        } = weights
        else {
            panic!("expected int8 weights");
        };

        assert_eq!(data.len(), 2);
        assert_eq!(scales, vec![2.0 / 127.0]);
        assert_eq!(block_size, 2);
        assert_eq!(num_elements, 2);
    }

    #[test]
    fn quantize_weights_quantizes_f32_weights_to_int4() {
        let weights = quantize_weights(
            Weights::F32(vec![7.0, -7.0, 0.0, 3.0]),
            2,
            2,
            Quantization::Int4,
        );
        let Weights::Int4 {
            data,
            scales,
            block_size,
            num_elements,
        } = weights
        else {
            panic!("expected int4 weights");
        };

        assert_eq!(data.len(), 2);
        assert_eq!(scales, vec![1.0]);
        assert_eq!(block_size, INT4_BLOCK_SIZE);
        assert_eq!(num_elements, 4);
    }
}
