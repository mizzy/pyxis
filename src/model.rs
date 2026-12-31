use crate::attention::Attention;
use crate::embedding::Embedding;
use crate::ffn::Ffn;
use crate::gguf::{GgufFile, invalid_data};
use crate::gpt2::{Gpt2, Gpt2Block, LayerNorm, split_qkv};
use crate::kv_cache::KvCache;
#[cfg(target_os = "macos")]
use crate::metal_forward::{MetalDecodeState, MetalForward};
#[cfg(target_os = "macos")]
use crate::metal_gpt2::{MetalGpt2, MetalGpt2State};
use crate::output_head::{LogitRows, OutputHead};
use crate::prompt::Prompt;
use crate::rmsnorm::RmsNorm;
use crate::safetensors::TensorStore;
use crate::sampler::Sampler;
use crate::tokenizer::{PyxisTokenizer, gguf_strings};
use crate::transformer::{Transformer, TransformerBlock};
use crate::weights::Weights;
use serde::Deserialize;
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;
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
    sampler: Sampler,
    hidden_dim: usize,
    num_layers: usize,
    kv_dim: usize,
}

enum Network {
    Qwen3 {
        transformer: Transformer,
        context_length: Option<usize>,
        #[cfg(target_os = "macos")]
        metal: Option<MetalForward>,
    },
    Gpt2(Gpt2),
    #[cfg(target_os = "macos")]
    Gpt2Metal(MetalGpt2),
}

impl Network {
    fn context_length(&self) -> Option<usize> {
        match self {
            Self::Qwen3 { context_length, .. } => *context_length,
            Self::Gpt2(gpt2) => Some(gpt2.context_length),
            #[cfg(target_os = "macos")]
            Self::Gpt2Metal(gpt2) => Some(gpt2.context_length),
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
    max_position_embeddings: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Quantization {
    Int8,
    Int4,
}

pub(crate) enum DecodeCache {
    Cpu(KvCache),
    #[cfg(target_os = "macos")]
    Metal(MetalDecodeState),
    #[cfg(target_os = "macos")]
    MetalGpt2(MetalGpt2State),
}

impl DecodeCache {
    pub(crate) fn truncate(&mut self, len: usize) {
        match self {
            Self::Cpu(cache) => cache.truncate(len),
            #[cfg(target_os = "macos")]
            Self::Metal(state) => state.truncate(len),
            #[cfg(target_os = "macos")]
            Self::MetalGpt2(state) => state.truncate(len),
        }
    }

    pub(crate) fn capacity(&self) -> Option<usize> {
        match self {
            Self::Cpu(_) => None,
            #[cfg(target_os = "macos")]
            Self::Metal(state) => Some(state.capacity()),
            #[cfg(target_os = "macos")]
            Self::MetalGpt2(state) => Some(state.capacity()),
        }
    }
}

impl Model {
    /// Loads a model, falling back to the CPU if `use_metal` is true but Metal is
    /// unavailable. Check [`Self::uses_metal`] for the loaded backend. GPT-2 on Metal
    /// requantizes matrices to int8, so its scores differ slightly from the CPU.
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
        let metal = if use_metal && let Some(metal) = crate::matmul::get_metal_ref() {
            MetalForward::new(metal, &transformer, &output_head).map_err(io::Error::other)?
        } else {
            None
        };

        Ok(Self {
            tokenizer,
            embedding,
            network: Network::Qwen3 {
                transformer,
                context_length: config.max_position_embeddings,
                #[cfg(target_os = "macos")]
                metal,
            },
            output_head,
            sampler,
            hidden_dim: config.hidden_size,
            num_layers: config.num_hidden_layers,
            kv_dim: config.num_key_value_heads * config.head_dim,
        })
    }

    fn load_gpt2(
        gguf: GgufFile,
        quantization: Option<Quantization>,
        use_metal: bool,
    ) -> io::Result<Self> {
        if quantization.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "GPT-2 quantization is not supported yet",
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
            return Err(invalid_data(
                "GPT-2 dimensions and attention head count must be greater than zero",
            ));
        }
        if !hidden.is_multiple_of(num_heads) {
            return Err(invalid_data(
                "GPT-2 hidden size must be divisible by attention head count",
            ));
        }
        if !eps.is_finite() || eps <= 0.0 {
            return Err(invalid_data(
                "GPT-2 layer norm epsilon must be finite and greater than zero",
            ));
        }
        let vocab_size = gguf_strings(&gguf, "tokenizer.ggml.tokens")?.len();
        let tokenizer = PyxisTokenizer::from_gguf(&gguf)?;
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
        let qkv_dim = 3 * hidden;
        for layer in 0..num_layers {
            let prefix = format!("blk.{layer}");
            let qkv_weight = gpt2_tensor(
                &gguf,
                &format!("{prefix}.attn_qkv.weight"),
                &[hidden, qkv_dim],
            )?;
            let qkv_bias = gpt2_tensor(&gguf, &format!("{prefix}.attn_qkv.bias"), &[qkv_dim])?;
            let qkv = split_qkv(&qkv_weight, &qkv_bias, hidden)
                .map(|(weight, bias)| (gpt2_weights(weight, hidden, use_metal), bias));
            drop(qkv_weight);
            drop(qkv_bias);
            blocks.push(Gpt2Block {
                attn_norm: load_norm(&format!("{prefix}.attn_norm"))?,
                qkv,
                attn_output: gpt2_weights(
                    gpt2_tensor(
                        &gguf,
                        &format!("{prefix}.attn_output.weight"),
                        &[hidden, hidden],
                    )?,
                    hidden,
                    use_metal,
                ),
                attn_output_bias: gpt2_tensor(
                    &gguf,
                    &format!("{prefix}.attn_output.bias"),
                    &[hidden],
                )?,
                ffn_norm: load_norm(&format!("{prefix}.ffn_norm"))?,
                ffn_up: gpt2_weights(
                    gpt2_tensor(
                        &gguf,
                        &format!("{prefix}.ffn_up.weight"),
                        &[hidden, intermediate],
                    )?,
                    hidden,
                    use_metal,
                ),
                ffn_up_bias: gpt2_tensor(&gguf, &format!("{prefix}.ffn_up.bias"), &[intermediate])?,
                ffn_down: gpt2_weights(
                    gpt2_tensor(
                        &gguf,
                        &format!("{prefix}.ffn_down.weight"),
                        &[intermediate, hidden],
                    )?,
                    intermediate,
                    use_metal,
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
        let output_weight = gpt2_tensor(&gguf, "output.weight", &[hidden, vocab_size])?;
        let output_head = OutputHead::new(
            gpt2_weights(output_weight, hidden, use_metal),
            vocab_size,
            hidden,
        );
        let network = {
            #[cfg(target_os = "macos")]
            {
                if use_metal && let Some(metal) = crate::matmul::get_metal_ref() {
                    Network::Gpt2Metal(MetalGpt2::new(metal, network).map_err(io::Error::other)?)
                } else {
                    Network::Gpt2(network)
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                Network::Gpt2(network)
            }
        };
        Ok(Self {
            tokenizer,
            embedding: Embedding::new(token_embedding, vocab_size, hidden),
            network,
            output_head,
            // Use greedy decoding for deterministic GPT-2 conversion.
            sampler: Sampler::new(0.0, 1.0, 1.0),
            hidden_dim: hidden,
            num_layers,
            kv_dim: hidden,
        })
    }

    /// Returns whether the loaded network runs on Metal.
    pub fn uses_metal(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            matches!(
                &self.network,
                Network::Qwen3 { metal: Some(_), .. } | Network::Gpt2Metal(_)
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new(self.num_layers, self.kv_dim)
    }

    /// Caches `text` for scoring continuations. See [`Prompt`] for details and an example.
    /// The returned handle owns a clone of this `Arc`.
    pub fn prompt(self: &Arc<Self>, text: &str) -> io::Result<Prompt> {
        Prompt::new(Arc::clone(self), text)
    }

    pub(crate) fn tokenizer(&self) -> &PyxisTokenizer {
        &self.tokenizer
    }

    pub(crate) fn context_length(&self) -> Option<usize> {
        self.network.context_length()
    }

    fn decode_step(
        &self,
        token_id: u32,
        start_pos: usize,
        cache: &mut DecodeCache,
    ) -> io::Result<Vec<f32>> {
        #[cfg(target_os = "macos")]
        if let (
            Network::Qwen3 {
                transformer,
                metal: Some(forward),
                ..
            },
            DecodeCache::Metal(state),
        ) = (&self.network, &mut *cache)
        {
            assert_eq!(state.len(), start_pos);
            let embedding = self.embedding.lookup(token_id as usize);
            return forward.decode(transformer, &self.output_head, state, embedding);
        }
        self.forward_tokens(&[token_id], start_pos, cache, LogitRows::Last)
    }

    /// Runs the prompt and returns a cache with room for `max_tokens` more positions,
    /// plus the logits for the token after the prompt.
    pub(crate) fn prefill(
        &self,
        token_ids: &[u32],
        max_tokens: usize,
    ) -> io::Result<(DecodeCache, Vec<f32>)> {
        #[cfg(not(target_os = "macos"))]
        let _ = max_tokens;
        let mut cache = match &self.network {
            #[cfg(target_os = "macos")]
            Network::Qwen3 {
                metal: Some(forward),
                ..
            } => {
                let capacity = token_ids.len().saturating_add(max_tokens);
                let capacity = self
                    .context_length()
                    .map_or(capacity, |limit| capacity.min(limit));
                DecodeCache::Metal(forward.new_state(capacity))
            }
            #[cfg(target_os = "macos")]
            Network::Gpt2Metal(gpt2) => {
                let capacity = token_ids
                    .len()
                    .saturating_add(max_tokens)
                    .min(gpt2.context_length);
                DecodeCache::MetalGpt2(gpt2.new_state(capacity))
            }
            _ => DecodeCache::Cpu(self.new_kv_cache()),
        };
        let logits = self.forward_tokens(token_ids, 0, &mut cache, LogitRows::Last)?;
        Ok((cache, logits))
    }

    /// Runs tokens from `start_pos`, returning row-major logits for every position when
    /// `rows` is `All`. Prefill uses the same path with only the last output row.
    pub(crate) fn forward_tokens(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        cache: &mut DecodeCache,
        rows: LogitRows,
    ) -> io::Result<Vec<f32>> {
        assert!(!token_ids.is_empty());
        let seq_len = token_ids.len();
        let mut x = Vec::with_capacity(seq_len * self.hidden_dim);
        for token_id in token_ids {
            x.extend_from_slice(self.embedding.lookup(*token_id as usize));
        }
        match (&self.network, cache) {
            #[cfg(target_os = "macos")]
            (
                Network::Qwen3 {
                    transformer,
                    metal: Some(forward),
                    ..
                },
                DecodeCache::Metal(state),
            ) => {
                assert_eq!(state.len(), start_pos);
                return forward.forward(transformer, &self.output_head, state, &x, rows);
            }
            (
                Network::Qwen3 {
                    transformer,
                    #[cfg(target_os = "macos")]
                        metal: None,
                    ..
                },
                DecodeCache::Cpu(cache),
            ) => {
                transformer.forward(&mut x, seq_len, start_pos, cache);
            }
            (Network::Gpt2(gpt2), DecodeCache::Cpu(cache)) => {
                gpt2.forward(&mut x, seq_len, start_pos, cache);
            }
            #[cfg(target_os = "macos")]
            (Network::Gpt2Metal(gpt2), DecodeCache::MetalGpt2(state)) => {
                assert_eq!(state.len(), start_pos);
                return gpt2.forward(&self.output_head, state, &x, rows);
            }
            #[cfg(target_os = "macos")]
            _ => panic!("decode cache does not match network backend"),
        }
        let hidden = match rows {
            LogitRows::Last => &x[(seq_len - 1) * self.hidden_dim..],
            LogitRows::All => &x,
        };
        Ok(self.output_head.logits_for_rows(hidden))
    }

    /// Returns the logits that predict each of `forced`, feeding `forced` itself
    /// (teacher forcing). Without `forced`, greedily decodes `num_tokens` tokens, EOS
    /// included, and returns them with their logits.
    fn logits_along(
        &self,
        prompt: &str,
        num_tokens: usize,
        forced: Option<&[u32]>,
    ) -> io::Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let prompt_ids = self.tokenizer.encode(prompt);
        if prompt_ids.is_empty() || num_tokens == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if let Some(limit) = self.network.context_length() {
            assert!(
                prompt_ids
                    .len()
                    .checked_add(num_tokens - 1)
                    .is_some_and(|positions| positions <= limit),
                "context length {limit} exceeded: prompt length {} + {num_tokens} output tokens - 1 positions",
                prompt_ids.len()
            );
        }
        let (mut cache, mut logits) = self.prefill(&prompt_ids, num_tokens)?;
        let mut tokens = Vec::with_capacity(num_tokens);
        let mut all_logits = Vec::with_capacity(num_tokens);
        for index in 0..num_tokens {
            let token = match forced {
                Some(forced) => forced[index],
                None => crate::output_head::argmax(&logits) as u32,
            };
            tokens.push(token);
            let next = (index + 1 < num_tokens)
                .then(|| self.decode_step(token, prompt_ids.len() + index, &mut cache))
                .transpose()?;
            all_logits.push(std::mem::replace(&mut logits, next.unwrap_or_default()));
        }
        Ok((tokens, all_logits))
    }

    /// Greedy decoding that does not stop at EOS, with the logits behind each choice.
    pub fn greedy_with_logits(&self, prompt: &str, num_tokens: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
        self.logits_along(prompt, num_tokens, None)
            .expect("inference failed")
    }

    /// The logits predicting each token of `tokens` when `tokens` follow `prompt`.
    pub fn teacher_forced_logits(&self, prompt: &str, tokens: &[u32]) -> Vec<Vec<f32>> {
        self.logits_along(prompt, tokens.len(), Some(tokens))
            .expect("inference failed")
            .1
    }

    /// Generates token IDs using greedy decoding, excluding EOS.
    pub fn greedy_token_ids(&self, prompt: &str, max_tokens: usize) -> Vec<u32> {
        let mut token_ids = self.tokenizer.encode(prompt);
        let max_tokens = self.generation_limit(token_ids.len(), max_tokens);
        let mut generated_token_ids = Vec::new();

        if token_ids.is_empty() || max_tokens == 0 {
            return generated_token_ids;
        }

        let (mut decode_cache, logits) = self
            .prefill(&token_ids, max_tokens)
            .expect("inference failed");
        let mut next_token_id = crate::output_head::argmax(&logits) as u32;

        for _ in 0..max_tokens {
            if next_token_id == self.tokenizer.eos_token_id() {
                break;
            }

            generated_token_ids.push(next_token_id);
            token_ids.push(next_token_id);

            let start_pos = token_ids.len() - 1;
            let logits = self
                .decode_step(next_token_id, start_pos, &mut decode_cache)
                .expect("inference failed");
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

        let (mut decode_cache, mut logits) = self
            .prefill(&token_ids, max_tokens)
            .expect("inference failed");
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
            let mut logits = self
                .decode_step(next_token_id, start_pos, &mut decode_cache)
                .expect("inference failed");
            next_token_id = self.sampler.sample(&mut logits, &token_ids) as u32;
        }

        self.tokenizer.decode(&generated_token_ids)
    }

    pub fn benchmark(&self, prompt: &str, max_tokens: usize) -> BenchmarkResult {
        let mut token_ids = self.tokenizer.encode(prompt);
        let max_tokens = self.generation_limit(token_ids.len(), max_tokens);
        if token_ids.is_empty() {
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
        let (mut warmup_cache, warmup_logits) =
            self.prefill(&token_ids, 1).expect("inference failed");
        let warmup_prefill_time_ms = elapsed_ms(warmup_start);
        if max_tokens > 0 {
            let token = crate::output_head::argmax(&warmup_logits) as u32;
            self.decode_step(token, seq_len, &mut warmup_cache)
                .expect("inference failed");
        }

        // Prefill ends with the first logits and a decode-ready cache.
        let prefill_start = Instant::now();
        let (mut decode_cache, mut logits) = self
            .prefill(&token_ids, max_tokens)
            .expect("inference failed");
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
                let mut logits = self
                    .decode_step(next_token_id, start_pos, &mut decode_cache)
                    .expect("inference failed");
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
        self.network.context_length().map_or(requested, |limit| {
            assert!(
                prompt_len <= limit,
                "prompt length {prompt_len} exceeds context length {limit}"
            );
            requested.min(limit - prompt_len)
        })
    }
}

fn gpt2_tensor(gguf: &GgufFile, name: &str, dims: &[usize]) -> io::Result<Vec<f32>> {
    let invalid = |message: String| invalid_data(format!("GPT-2 tensor {name}: {message}"));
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
    gguf.tensor_f32(name)
}

fn gpt2_weights(values: Vec<f32>, in_features: usize, use_metal: bool) -> Weights {
    #[cfg(target_os = "macos")]
    if use_metal && let Some(metal) = crate::matmul::get_metal_ref() {
        let weight = if in_features.is_multiple_of(32) {
            Weights::quantize_int8(&values, 32)
        } else {
            Weights::F32(values)
        };
        return weight.to_metal(metal, in_features);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (in_features, use_metal);
    Weights::F32(values)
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
                "tokenizer.json not found next to GGUF file: {}. GGUF tokenizer extraction is not supported yet for this architecture",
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
        max_position_embeddings: gguf
            .get_u32(&format!("{arch}.context_length"))
            .map(|value| value as usize),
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
        assert_eq!(config.max_position_embeddings, None);
    }

    #[test]
    fn model_config_reads_optional_context_length() {
        let config: ModelConfig = serde_json::from_value(serde_json::json!({
            "hidden_size": 8,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "intermediate_size": 12,
            "rms_norm_eps": 0.000001,
            "rope_theta": 1000000.0,
            "vocab_size": 5,
            "tie_word_embeddings": true,
            "max_position_embeddings": 1024
        }))
        .unwrap();
        assert_eq!(config.max_position_embeddings, Some(1024));
    }

    #[test]
    fn gguf_config_reads_optional_architecture_context_length() {
        use crate::gguf::{GgmlType, GgufTensorInfo, GgufValue};
        // Parse an empty file, then supply only the metadata needed by the config reader.
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.resize(32, 0);
        fs::write(file.path(), bytes).unwrap();
        let mut gguf = GgufFile::parse(file.path()).unwrap();
        gguf.metadata.insert(
            "general.architecture".into(),
            GgufValue::String("qwen3".into()),
        );
        for (key, value) in [
            ("embedding_length", 8),
            ("block_count", 2),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("feed_forward_length", 12),
        ] {
            gguf.metadata
                .insert(format!("qwen3.{key}"), GgufValue::U32(value));
        }
        gguf.metadata.insert(
            "qwen3.attention.layer_norm_rms_epsilon".into(),
            GgufValue::F32(1e-6),
        );
        gguf.metadata
            .insert("qwen3.rope.freq_base".into(), GgufValue::F32(1_000_000.0));
        gguf.tensors.push(GgufTensorInfo {
            name: "token_embd.weight".into(),
            dims: vec![8, 5],
            tensor_type: GgmlType::F32,
            offset: 0,
        });
        assert_eq!(
            config_from_gguf(&gguf).unwrap().max_position_embeddings,
            None
        );
        gguf.metadata
            .insert("qwen3.context_length".into(), GgufValue::U32(1024));
        assert_eq!(
            config_from_gguf(&gguf).unwrap().max_position_embeddings,
            Some(1024)
        );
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
