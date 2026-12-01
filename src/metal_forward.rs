//! Single-token decode in one serial compute encoder, with one submission and wait.
//! Matrix weights remain owned by Transformer/OutputHead and are borrowed through accessors.

use crate::kv_cache::KvCache;
use crate::metal_kernels::{MetalKernels, MetalLayerCache, MetalRopeTable};
use crate::metal_matmul::MetalMatmul;
use crate::output_head::OutputHead;
use crate::rmsnorm::RmsNorm;
use crate::transformer::Transformer;
use metal::{Buffer, BufferRef, MTLCommandBufferStatus};
use std::mem;

struct MetalNorm {
    weight: Buffer,
    eps: f32,
}

impl MetalNorm {
    fn new(metal: &MetalMatmul, norm: &RmsNorm) -> Self {
        let (weight, eps) = norm.metal_parts();
        Self {
            weight: metal.create_buffer(weight),
            eps,
        }
    }
}

struct LayerNorms {
    input: MetalNorm,
    q: Option<MetalNorm>,
    k: Option<MetalNorm>,
    post_attn: MetalNorm,
}

/// Model-lifetime pipelines, normalization weights, and dimensions.
pub(crate) struct MetalForward {
    matmul: &'static MetalMatmul,
    kernels: MetalKernels,
    layers: Vec<LayerNorms>,
    final_norm: MetalNorm,
    hidden_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    intermediate_size: usize,
    vocab_size: usize,
    rope_theta: f32,
}

/// Per-generation, fixed-capacity shared storage. Only the initialized KV prefix is read.
pub(crate) struct MetalDecodeState {
    hidden: Buffer,
    residual: Buffer,
    normed: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn_out: Buffer,
    gate: Buffer,
    up: Buffer,
    scores: Buffer,
    logits: Buffer,
    caches: Vec<MetalLayerCache>,
    rope: MetalRopeTable,
    capacity: usize,
    len: usize,
}

impl MetalDecodeState {
    pub(crate) fn len(&self) -> usize {
        self.len
    }
}

impl MetalForward {
    pub(crate) fn new(
        matmul: &'static MetalMatmul,
        transformer: &Transformer,
        output_head: &OutputHead,
    ) -> Result<Option<Self>, String> {
        let (blocks, final_norm, hidden_dim) = transformer.metal_parts();
        let (output_weight, vocab_size, output_hidden_dim) = output_head.metal_parts();
        if !output_weight.is_metal()
            || blocks.iter().any(|block| {
                let (_, attention, _, ffn) = block.metal_parts();
                attention
                    .projection_weights()
                    .into_iter()
                    .chain(ffn.projection_weights())
                    .any(|weight| !weight.is_metal())
            })
        {
            return Ok(None);
        }
        let Some(first_block) = blocks.first() else {
            return Ok(None);
        };
        let (_, attention, _, ffn) = first_block.metal_parts();
        let (attn_hidden_dim, num_q_heads, num_kv_heads, head_dim) = attention.dimensions();
        let (ffn_hidden_dim, intermediate_size) = ffn.dimensions();
        let rope_theta = attention.rope_theta();
        assert_eq!(hidden_dim, output_hidden_dim);
        assert_eq!(hidden_dim, attn_hidden_dim);
        assert_eq!(hidden_dim, ffn_hidden_dim);

        let kernels = MetalKernels::new(matmul.device())?;
        let layers = blocks
            .iter()
            .map(|block| {
                let (input, attention, post_attn, ffn) = block.metal_parts();
                assert_eq!(
                    attention.dimensions(),
                    (hidden_dim, num_q_heads, num_kv_heads, head_dim)
                );
                assert_eq!(ffn.dimensions(), (hidden_dim, intermediate_size));
                assert_eq!(attention.rope_theta(), rope_theta);
                let [q_norm, k_norm] = attention.qk_norms();
                LayerNorms {
                    input: MetalNorm::new(matmul, input),
                    q: q_norm.map(|norm| MetalNorm::new(matmul, norm)),
                    k: k_norm.map(|norm| MetalNorm::new(matmul, norm)),
                    post_attn: MetalNorm::new(matmul, post_attn),
                }
            })
            .collect();

        Ok(Some(Self {
            matmul,
            kernels,
            layers,
            final_norm: MetalNorm::new(matmul, final_norm),
            hidden_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            q_dim: num_q_heads * head_dim,
            kv_dim: num_kv_heads * head_dim,
            intermediate_size,
            vocab_size,
            rope_theta,
        }))
    }

    /// Prefill has completed on the existing path. Copy each layer's CPU KV prefix once,
    /// directly into new shared buffers, before submitting any decode work.
    pub(crate) fn new_state(
        &self,
        prefill: &KvCache,
        prompt_len: usize,
        capacity: usize,
    ) -> MetalDecodeState {
        assert!(capacity > 0, "Metal decode capacity must be positive");
        assert!(
            prompt_len <= capacity,
            "Metal decode capacity exceeded: prompt length {prompt_len}, capacity {capacity}"
        );
        assert_eq!(prefill.layers().len(), self.layers.len());
        let caches = prefill
            .layers()
            .iter()
            .map(|layer| {
                assert_eq!(layer.len(), prompt_len);
                assert_eq!(layer.keys().len(), prompt_len * self.kv_dim);
                assert_eq!(layer.values().len(), prompt_len * self.kv_dim);
                let cache = MetalLayerCache::new(self.matmul.device(), capacity, self.kv_dim);
                write_shared(cache.keys(), layer.keys());
                write_shared(cache.values(), layer.values());
                cache
            })
            .collect();
        let scratch = |count| self.matmul.create_scratch_buffer(count);
        MetalDecodeState {
            hidden: scratch(self.hidden_dim),
            residual: scratch(self.hidden_dim),
            normed: scratch(self.hidden_dim),
            q: scratch(self.q_dim),
            k: scratch(self.kv_dim),
            v: scratch(self.kv_dim),
            attn_out: scratch(self.q_dim),
            gate: scratch(self.intermediate_size),
            up: scratch(self.intermediate_size),
            scores: scratch(self.num_q_heads.checked_mul(capacity).unwrap()),
            logits: scratch(self.vocab_size),
            caches,
            rope: MetalRopeTable::new(
                self.matmul.device(),
                capacity,
                self.head_dim,
                self.rope_theta,
            ),
            capacity,
            len: prompt_len,
        }
    }

    pub(crate) fn decode(
        &self,
        transformer: &Transformer,
        output_head: &OutputHead,
        state: &mut MetalDecodeState,
        embedding: &[f32],
    ) -> Vec<f32> {
        assert!(
            state.len < state.capacity,
            "Metal decode capacity exceeded: cached length {}, capacity {}",
            state.len,
            state.capacity
        );
        assert_eq!(embedding.len(), self.hidden_dim);
        let start_pos = state.len;
        let cached_len = start_pos + 1;
        // The previous decode waited for completion; no GPU work can still access hidden.
        write_shared(&state.hidden, embedding);

        objc::rc::autoreleasepool(|| {
            let commands = self.matmul.command_queue().new_command_buffer();
            // Default serial dispatch, tracked resources, and retained buffer references.
            let encoder = commands.new_compute_command_encoder();
            let (blocks, _, _) = transformer.metal_parts();
            for ((block, norms), cache) in blocks.iter().zip(&self.layers).zip(&state.caches) {
                let (_, attention, _, ffn) = block.metal_parts();
                let [wq, wk, wv, wo] = attention.projection_weights();
                let [gate_proj, up_proj, down_proj] = ffn.projection_weights();
                self.kernels.encode_rmsnorm_into(
                    encoder,
                    &state.hidden,
                    &norms.input.weight,
                    &state.normed,
                    1,
                    self.hidden_dim,
                    norms.input.eps,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &state.normed,
                    wq,
                    &state.q,
                    1,
                    self.q_dim,
                    self.hidden_dim,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &state.normed,
                    wk,
                    &state.k,
                    1,
                    self.kv_dim,
                    self.hidden_dim,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &state.normed,
                    wv,
                    &state.v,
                    1,
                    self.kv_dim,
                    self.hidden_dim,
                );
                self.kernels.encode_qk_rmsnorm_rope(
                    encoder,
                    &state.q,
                    norms.q.as_ref().map(|norm| norm.weight.as_ref()),
                    &state.rope,
                    1,
                    self.num_q_heads,
                    start_pos,
                    norms.q.as_ref().map_or(0.0, |norm| norm.eps),
                );
                self.kernels.encode_qk_rmsnorm_rope(
                    encoder,
                    &state.k,
                    norms.k.as_ref().map(|norm| norm.weight.as_ref()),
                    &state.rope,
                    1,
                    self.num_kv_heads,
                    start_pos,
                    norms.k.as_ref().map_or(0.0, |norm| norm.eps),
                );
                self.kernels
                    .encode_kv_append(encoder, &state.k, &state.v, cache, start_pos, 1);
                self.kernels.encode_attention_scores(
                    encoder,
                    &state.q,
                    cache,
                    &state.scores,
                    1,
                    start_pos,
                    self.num_q_heads,
                    self.head_dim,
                );
                self.kernels
                    .encode_softmax(encoder, &state.scores, self.num_q_heads, cached_len);
                self.kernels.encode_weighted_v(
                    encoder,
                    &state.scores,
                    cache,
                    &state.attn_out,
                    1,
                    cached_len,
                    self.num_q_heads,
                    self.head_dim,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &state.attn_out,
                    wo,
                    &state.residual,
                    1,
                    self.hidden_dim,
                    self.q_dim,
                );
                self.kernels.encode_residual_add(
                    encoder,
                    &state.residual,
                    &state.hidden,
                    self.hidden_dim,
                );
                self.kernels.encode_rmsnorm_into(
                    encoder,
                    &state.residual,
                    &norms.post_attn.weight,
                    &state.normed,
                    1,
                    self.hidden_dim,
                    norms.post_attn.eps,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &state.normed,
                    gate_proj,
                    &state.gate,
                    1,
                    self.intermediate_size,
                    self.hidden_dim,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &state.normed,
                    up_proj,
                    &state.up,
                    1,
                    self.intermediate_size,
                    self.hidden_dim,
                );
                self.kernels.encode_silu_mul(
                    encoder,
                    &state.gate,
                    &state.up,
                    self.intermediate_size,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &state.gate,
                    down_proj,
                    &state.hidden,
                    1,
                    self.hidden_dim,
                    self.intermediate_size,
                );
                self.kernels.encode_residual_add(
                    encoder,
                    &state.hidden,
                    &state.residual,
                    self.hidden_dim,
                );
            }
            self.kernels.encode_rmsnorm(
                encoder,
                &state.hidden,
                &self.final_norm.weight,
                1,
                self.hidden_dim,
                self.final_norm.eps,
            );
            let (weight, _, _) = output_head.metal_parts();
            self.matmul.encode_matmul(
                encoder,
                &state.hidden,
                weight,
                &state.logits,
                1,
                self.vocab_size,
                self.hidden_dim,
            );
            encoder.end_encoding();
            commands.commit();
            commands.wait_until_completed();
            assert_eq!(
                commands.status(),
                MTLCommandBufferStatus::Completed,
                "Metal decode command buffer failed"
            );
        });

        state.len = cached_len;
        // Shared logits are only read after the single completion wait above.
        unsafe {
            std::slice::from_raw_parts(state.logits.contents().cast::<f32>(), self.vocab_size)
        }
        .to_vec()
    }
}

fn write_shared(buffer: &BufferRef, values: &[f32]) {
    assert!(buffer.length() >= mem::size_of_val(values) as u64);
    // All callers own idle shared storage: either freshly allocated or previously waited on.
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), buffer.contents().cast(), values.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::Attention;
    use crate::ffn::Ffn;
    use crate::transformer::TransformerBlock;
    use crate::weights::Weights;

    const HIDDEN_DIM: usize = 32;
    const Q_HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 16;
    const KV_DIM: usize = KV_HEADS * HEAD_DIM;
    const INTERMEDIATE: usize = 96;
    const VOCAB_SIZE: usize = 37;

    fn random_values(count: usize, seed: &mut u64) -> Vec<f32> {
        (0..count)
            .map(|_| {
                *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                ((*seed >> 40) as u32) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
            })
            .collect()
    }

    fn synthetic_model(metal: &MetalMatmul) -> (Transformer, OutputHead) {
        let mut seed = 317;
        let mut matrix_index = 0;
        let mut matrix = |out_features, in_features| {
            let values: Vec<_> = random_values(out_features * in_features, &mut seed)
                .into_iter()
                .map(|value| value * 0.125)
                .collect();
            let weight = match matrix_index % 3 {
                0 => Weights::F32(values),
                1 => Weights::Bf16(
                    values
                        .into_iter()
                        .map(|value| half::bf16::from_f32(value).to_bits())
                        .collect(),
                ),
                _ => Weights::quantize_int8(&values, 32),
            };
            matrix_index += 1;
            weight.to_metal(metal, in_features)
        };
        let norm = |width, offset| {
            RmsNorm::new((0..width).map(|i| offset + i as f32 * 0.01).collect(), 1e-6)
        };
        let mut blocks = Vec::new();
        for layer in 0..2 {
            let attention = Attention::new(
                matrix(Q_HEADS * HEAD_DIM, HIDDEN_DIM),
                matrix(KV_DIM, HIDDEN_DIM),
                matrix(KV_DIM, HIDDEN_DIM),
                matrix(HIDDEN_DIM, Q_HEADS * HEAD_DIM),
                (layer == 0).then(|| norm(HEAD_DIM, 0.9)),
                (layer == 1).then(|| norm(HEAD_DIM, 1.1)),
                HIDDEN_DIM,
                Q_HEADS,
                KV_HEADS,
                HEAD_DIM,
                1_000_000.0,
            );
            let ffn = Ffn::new(
                matrix(INTERMEDIATE, HIDDEN_DIM),
                matrix(INTERMEDIATE, HIDDEN_DIM),
                matrix(HIDDEN_DIM, INTERMEDIATE),
                HIDDEN_DIM,
                INTERMEDIATE,
            );
            blocks.push(TransformerBlock::new(
                norm(HIDDEN_DIM, 0.8),
                attention,
                norm(HIDDEN_DIM, 1.0),
                ffn,
            ));
        }
        (
            Transformer::new(blocks, norm(HIDDEN_DIM, 0.9), HIDDEN_DIM),
            OutputHead::new(matrix(VOCAB_SIZE, HIDDEN_DIM), VOCAB_SIZE, HIDDEN_DIM),
        )
    }

    #[test]
    fn metal_decode_logits_match_per_op_after_prefill() {
        if metal::Device::system_default().is_none() {
            eprintln!("Metal device not available, skipping synthetic decode test");
            return;
        }
        let metal = crate::matmul::get_metal_ref().expect("compile matmul pipelines");
        let (transformer, output_head) = synthetic_model(metal);
        let forward = MetalForward::new(metal, &transformer, &output_head)
            .expect("compile decode pipelines")
            .expect("synthetic model has all Metal matrices");
        let prompt_len = 3;
        let capacity = prompt_len + 2;
        let mut seed = 419;
        let mut prompt = random_values(prompt_len * HIDDEN_DIM, &mut seed);
        let mut cache = KvCache::new(2, KV_DIM);
        transformer.forward(&mut prompt, prompt_len, 0, &mut cache);
        let mut state = forward.new_state(&cache, prompt_len, capacity);

        // The prefill handoff must copy every layer's initialized prefix exactly.
        for (gpu, cpu) in state.caches.iter().zip(cache.layers()) {
            let keys = unsafe {
                std::slice::from_raw_parts(gpu.keys().contents().cast::<f32>(), cpu.keys().len())
            };
            let values = unsafe {
                std::slice::from_raw_parts(
                    gpu.values().contents().cast::<f32>(),
                    cpu.values().len(),
                )
            };
            assert_eq!(keys, cpu.keys());
            assert_eq!(values, cpu.values());
        }

        // Include a second token to exercise buffer reuse and the last capacity position.
        for start_pos in prompt_len..capacity {
            let embedding = random_values(HIDDEN_DIM, &mut seed);
            let mut hidden = embedding.clone();
            transformer.forward(&mut hidden, 1, start_pos, &mut cache);
            let expected = output_head.logits(&hidden);
            let actual = forward.decode(&transformer, &output_head, &mut state, &embedding);
            assert_eq!(actual.len(), expected.len());
            let mut max_abs = 0.0_f32;
            for (&actual, &expected) in actual.iter().zip(&expected) {
                assert!(actual.is_finite() && expected.is_finite());
                max_abs = max_abs.max((actual - expected).abs());
            }
            eprintln!(
                "Metal decode vs per-op at position {start_pos}: max abs difference = {max_abs:.9e}"
            );
            assert!(max_abs <= 1e-5, "decode logits differ by {max_abs}");
            assert_eq!(state.len(), start_pos + 1);
            assert_eq!(state.capacity, capacity);
        }

        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            forward.decode(&transformer, &output_head, &mut state, &[0.0; HIDDEN_DIM])
        }))
        .expect_err("decode past fixed capacity must panic");
        let message = panic
            .downcast_ref::<String>()
            .expect("capacity panic message");
        assert!(message.contains("Metal decode capacity exceeded"));
    }
}
