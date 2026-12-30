//! Prefill and single-token decode on the GPU. Each call encodes every layer into one serial
//! compute encoder and makes one submission and wait.
//! Matrix weights remain owned by Transformer/OutputHead and are borrowed through accessors.

use crate::metal_kernels::{MetalKernels, MetalLayerCache, MetalRopeTable, submit_and_wait};
use crate::metal_matmul::MetalMatmul;
use crate::output_head::{LogitRows, OutputHead};
use crate::rmsnorm::RmsNorm;
use crate::transformer::Transformer;
use metal::{Buffer, BufferRef, ComputeCommandEncoderRef};
use std::io;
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
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    intermediate_size: usize,
    vocab_size: usize,
    rope_theta: f32,
}

/// Shared activation storage for a fixed number of rows (token positions).
struct Activations {
    rows: usize,
    hidden: Buffer,
    residual: Buffer,
    normed: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn_out: Buffer,
    gate: Buffer,
    up: Buffer,
}

/// Per-generation, fixed-capacity shared storage. Only the initialized KV prefix is read.
pub(crate) struct MetalDecodeState {
    activations: Activations,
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

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn truncate(&mut self, len: usize) {
        assert!(len <= self.len);
        self.len = len;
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

        let kernels = MetalKernels::new(matmul.device(), head_dim)?;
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
            head_dim,
            q_dim: num_q_heads * head_dim,
            kv_dim: num_kv_heads * head_dim,
            intermediate_size,
            vocab_size,
            rope_theta,
        }))
    }

    fn activations(&self, rows: usize) -> Activations {
        let scratch = |width: usize| {
            self.matmul
                .create_scratch_buffer(rows.checked_mul(width).unwrap())
        };
        Activations {
            rows,
            hidden: scratch(self.hidden_dim),
            residual: scratch(self.hidden_dim),
            normed: scratch(self.hidden_dim),
            q: scratch(self.q_dim),
            k: scratch(self.kv_dim),
            v: scratch(self.kv_dim),
            attn_out: scratch(self.q_dim),
            gate: scratch(self.intermediate_size),
            up: scratch(self.intermediate_size),
        }
    }

    /// Allocates storage for `capacity` positions in total, prompt included.
    pub(crate) fn new_state(&self, capacity: usize) -> MetalDecodeState {
        MetalDecodeState {
            activations: self.activations(1),
            logits: self.matmul.create_scratch_buffer(self.vocab_size),
            caches: (0..self.layers.len())
                .map(|_| MetalLayerCache::new(self.matmul.device(), capacity, self.kv_dim))
                .collect(),
            rope: MetalRopeTable::new(
                self.matmul.device(),
                capacity,
                self.head_dim,
                self.rope_theta,
            ),
            capacity,
            len: 0,
        }
    }

    /// Appends several positions to the initialized prefix in one GPU submission.
    /// Prompts compute only the last position's logits; continuations compute every row.
    pub(crate) fn forward(
        &self,
        transformer: &Transformer,
        output_head: &OutputHead,
        state: &mut MetalDecodeState,
        embeddings: &[f32],
        output_rows: LogitRows,
    ) -> io::Result<Vec<f32>> {
        assert!(!embeddings.is_empty());
        assert_eq!(embeddings.len() % self.hidden_dim, 0);
        let rows = embeddings.len() / self.hidden_dim;
        assert!(
            rows <= state.capacity - state.len,
            "Metal decode capacity exceeded"
        );
        let prompt = self.activations(rows);
        write_shared(&prompt.hidden, embeddings);
        let last_row_bytes = mem::size_of_val(&embeddings[..self.hidden_dim]) as u64;
        let all_logits = match output_rows {
            LogitRows::Last => None,
            LogitRows::All => Some(self.matmul.create_scratch_buffer(rows * self.vocab_size)),
        };
        let (output, output_count) = match &all_logits {
            None => (&state.logits, 1),
            Some(logits) => (logits, rows),
        };

        let logits = self.run(
            |commands| {
                let encoder = commands.new_compute_command_encoder();
                self.encode_layers(encoder, transformer, &prompt, state, rows, state.len);
                match output_rows {
                    LogitRows::All => {
                        self.encode_output_head(encoder, output_head, &prompt.hidden, output, rows);
                        encoder.end_encoding();
                    }
                    LogitRows::Last => {
                        encoder.end_encoding();
                        // Keep prefill's output-head work limited to the last position.
                        let blit = commands.new_blit_command_encoder();
                        blit.copy_from_buffer(
                            &prompt.hidden,
                            (rows - 1) as u64 * last_row_bytes,
                            &state.activations.hidden,
                            0,
                            last_row_bytes,
                        );
                        blit.end_encoding();
                        let encoder = commands.new_compute_command_encoder();
                        self.encode_output_head(
                            encoder,
                            output_head,
                            &state.activations.hidden,
                            output,
                            1,
                        );
                        encoder.end_encoding();
                    }
                }
            },
            output,
            output_count,
        )?;
        state.len += rows;
        Ok(logits)
    }

    pub(crate) fn decode(
        &self,
        transformer: &Transformer,
        output_head: &OutputHead,
        state: &mut MetalDecodeState,
        embedding: &[f32],
    ) -> io::Result<Vec<f32>> {
        assert!(
            state.len < state.capacity,
            "Metal decode capacity exceeded: cached length {}, capacity {}",
            state.len,
            state.capacity
        );
        assert_eq!(embedding.len(), self.hidden_dim);
        // The previous call waited for completion; no GPU work can still access hidden.
        write_shared(&state.activations.hidden, embedding);
        let logits = self.run(
            |commands| {
                // Default serial dispatch, tracked resources, and retained buffer references.
                let encoder = commands.new_compute_command_encoder();
                self.encode_layers(
                    encoder,
                    transformer,
                    &state.activations,
                    state,
                    1,
                    state.len,
                );
                self.encode_output_head(
                    encoder,
                    output_head,
                    &state.activations.hidden,
                    &state.logits,
                    1,
                );
                encoder.end_encoding();
            },
            &state.logits,
            1,
        )?;
        state.len += 1;
        Ok(logits)
    }

    /// Encodes into one command buffer, submits it, waits, and reads the output logits.
    fn run(
        &self,
        encode: impl FnOnce(&metal::CommandBufferRef),
        logits: &BufferRef,
        rows: usize,
    ) -> io::Result<Vec<f32>> {
        objc::rc::autoreleasepool(|| {
            let commands = self.matmul.command_queue().new_command_buffer();
            encode(commands);
            submit_and_wait(commands)
        })?;
        // Shared logits are only read after the completion wait above.
        Ok(unsafe {
            std::slice::from_raw_parts(logits.contents().cast::<f32>(), rows * self.vocab_size)
        }
        .to_vec())
    }

    /// All transformer layers for `rows` positions starting at `start_pos`. Their K/V are
    /// appended to the state's caches; the result is left in `activations.hidden`.
    fn encode_layers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        transformer: &Transformer,
        activations: &Activations,
        state: &MetalDecodeState,
        rows: usize,
        start_pos: usize,
    ) {
        assert_eq!(rows, activations.rows);
        assert!(start_pos.checked_add(rows).unwrap() <= state.capacity);
        let a = activations;
        let (blocks, _, _) = transformer.metal_parts();
        for (layer, ((block, norms), cache)) in blocks
            .iter()
            .zip(&self.layers)
            .zip(&state.caches)
            .enumerate()
        {
            let (_, attention, _, ffn) = block.metal_parts();
            let [wq, wk, wv, wo] = attention.projection_weights();
            let [gate_proj, up_proj, down_proj] = ffn.projection_weights();
            // Later input norms are encoded with the preceding layer's residual add.
            if layer == 0 {
                self.kernels.encode_rmsnorm_into(
                    encoder,
                    &a.hidden,
                    &norms.input.weight,
                    &a.normed,
                    rows,
                    self.hidden_dim,
                    norms.input.eps,
                );
            }
            if rows != 1
                || !self.matmul.encode_qkv_q8(
                    encoder,
                    &a.normed,
                    [wq, wk, wv],
                    [&a.q, &a.k, &a.v],
                    self.q_dim,
                    self.kv_dim,
                    self.hidden_dim,
                )
            {
                self.matmul.encode_matmul(
                    encoder,
                    &a.normed,
                    wq,
                    &a.q,
                    rows,
                    self.q_dim,
                    self.hidden_dim,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &a.normed,
                    wk,
                    &a.k,
                    rows,
                    self.kv_dim,
                    self.hidden_dim,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &a.normed,
                    wv,
                    &a.v,
                    rows,
                    self.kv_dim,
                    self.hidden_dim,
                );
            }
            self.kernels.encode_qk_rmsnorm_rope_kv_append(
                encoder,
                &a.q,
                &a.k,
                &a.v,
                norms.q.as_ref().map(|norm| norm.weight.as_ref()),
                norms.k.as_ref().map(|norm| norm.weight.as_ref()),
                &state.rope,
                cache,
                rows,
                self.num_q_heads,
                start_pos,
                norms.q.as_ref().map_or(0.0, |norm| norm.eps),
                norms.k.as_ref().map_or(0.0, |norm| norm.eps),
            );
            self.kernels.encode_attention(
                encoder,
                &a.q,
                cache,
                &a.attn_out,
                rows,
                start_pos,
                self.num_q_heads,
                self.head_dim,
            );
            self.matmul.encode_matmul(
                encoder,
                &a.attn_out,
                wo,
                &a.residual,
                rows,
                self.hidden_dim,
                self.q_dim,
            );
            self.kernels.encode_residual_rmsnorm(
                encoder,
                &a.residual,
                &a.hidden,
                &norms.post_attn.weight,
                &a.normed,
                rows,
                self.hidden_dim,
                norms.post_attn.eps,
            );
            if rows != 1
                || !self.matmul.encode_gate_up_silu_q8(
                    encoder,
                    &a.normed,
                    gate_proj,
                    up_proj,
                    &a.gate,
                    &a.up,
                    self.intermediate_size,
                    self.hidden_dim,
                )
            {
                self.matmul.encode_matmul(
                    encoder,
                    &a.normed,
                    gate_proj,
                    &a.gate,
                    rows,
                    self.intermediate_size,
                    self.hidden_dim,
                );
                self.matmul.encode_matmul(
                    encoder,
                    &a.normed,
                    up_proj,
                    &a.up,
                    rows,
                    self.intermediate_size,
                    self.hidden_dim,
                );
                self.kernels.encode_silu_mul(
                    encoder,
                    &a.gate,
                    &a.up,
                    rows * self.intermediate_size,
                );
            }
            self.matmul.encode_matmul(
                encoder,
                &a.gate,
                down_proj,
                &a.hidden,
                rows,
                self.hidden_dim,
                self.intermediate_size,
            );
            if let Some(next) = self.layers.get(layer + 1) {
                self.kernels.encode_residual_rmsnorm(
                    encoder,
                    &a.hidden,
                    &a.residual,
                    &next.input.weight,
                    &a.normed,
                    rows,
                    self.hidden_dim,
                    next.input.eps,
                );
            } else {
                self.kernels.encode_residual_add(
                    encoder,
                    &a.hidden,
                    &a.residual,
                    rows * self.hidden_dim,
                );
            }
        }
    }

    /// Final norm (in place) and output head for the requested rows.
    fn encode_output_head(
        &self,
        encoder: &ComputeCommandEncoderRef,
        output_head: &OutputHead,
        hidden: &BufferRef,
        logits: &BufferRef,
        rows: usize,
    ) {
        self.kernels.encode_rmsnorm(
            encoder,
            hidden,
            &self.final_norm.weight,
            rows,
            self.hidden_dim,
            self.final_norm.eps,
        );
        let (weight, _, _) = output_head.metal_parts();
        self.matmul.encode_matmul(
            encoder,
            hidden,
            weight,
            logits,
            rows,
            self.vocab_size,
            self.hidden_dim,
        );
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
    use crate::kv_cache::KvCache;
    use crate::transformer::TransformerBlock;
    use crate::weights::Weights;

    const HIDDEN_DIM: usize = 32;
    const Q_HEADS: usize = 4;
    const KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 16;
    const KV_DIM: usize = KV_HEADS * HEAD_DIM;
    const INTERMEDIATE: usize = 96;
    const VOCAB_SIZE: usize = 37;

    fn prefill(
        forward: &MetalForward,
        transformer: &Transformer,
        output_head: &OutputHead,
        embeddings: &[f32],
        capacity: usize,
    ) -> (MetalDecodeState, Vec<f32>) {
        let mut state = forward.new_state(capacity);
        let logits = forward
            .forward(
                transformer,
                output_head,
                &mut state,
                embeddings,
                LogitRows::Last,
            )
            .unwrap();
        (state, logits)
    }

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

    fn max_abs_difference(actual: &[f32], expected: &[f32]) -> f32 {
        assert_eq!(actual.len(), expected.len());
        actual
            .iter()
            .zip(expected)
            .map(|(&actual, &expected)| {
                assert!(actual.is_finite() && expected.is_finite());
                (actual - expected).abs()
            })
            .fold(0.0, f32::max)
    }

    fn shared_prefix(buffer: &BufferRef, len: usize) -> &[f32] {
        unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), len) }
    }

    #[test]
    fn metal_batched_continuation_matches_decode_and_restores_the_prefix() {
        let Some(metal) = crate::matmul::get_metal_ref() else {
            eprintln!("Metal is unavailable; skipping synthetic batched continuation test");
            return;
        };
        let (transformer, head) = synthetic_model(metal);
        let forward = MetalForward::new(metal, &transformer, &head)
            .unwrap()
            .unwrap();
        let mut seed = 173;
        let prompt = random_values(3 * HIDDEN_DIM, &mut seed);
        let candidate = random_values(5 * HIDDEN_DIM, &mut seed);
        let (mut reference, _) = prefill(&forward, &transformer, &head, &prompt, 8);
        let expected: Vec<_> = candidate
            .as_chunks::<HIDDEN_DIM>()
            .0
            .iter()
            .flat_map(|row| {
                forward
                    .decode(&transformer, &head, &mut reference, row)
                    .unwrap()
            })
            .collect();
        let (mut state, _) = prefill(&forward, &transformer, &head, &prompt, 8);
        let prefix: Vec<_> = state
            .caches
            .iter()
            .map(|cache| {
                (
                    shared_prefix(cache.keys(), 3 * KV_DIM).to_vec(),
                    shared_prefix(cache.values(), 3 * KV_DIM).to_vec(),
                )
            })
            .collect();
        let actual = forward
            .forward(
                &transformer,
                &head,
                &mut state,
                &candidate,
                crate::output_head::LogitRows::All,
            )
            .unwrap();
        assert_eq!(state.len(), 8);
        assert_eq!(state.capacity(), 8);
        let difference = max_abs_difference(&actual, &expected);
        eprintln!("Metal batched continuation vs decode: max |logit difference|={difference:.9e}");
        assert!(
            difference <= 1e-5,
            "batched continuation differs by {difference:e}"
        );
        state.truncate(3);
        assert_eq!(state.len(), 3);
        for (cache, (keys, values)) in state.caches.iter().zip(prefix) {
            assert_eq!(shared_prefix(cache.keys(), keys.len()), keys);
            assert_eq!(shared_prefix(cache.values(), values.len()), values);
        }
        assert_eq!(
            forward
                .forward(
                    &transformer,
                    &head,
                    &mut state,
                    &candidate,
                    crate::output_head::LogitRows::All
                )
                .unwrap(),
            actual
        );
    }

    /// The per-op path (CPU attention, norms and SiLU; each matmul its own Metal submission)
    /// is the previous prefill implementation and the decode reference.
    #[test]
    fn metal_prefill_and_decode_match_per_op() {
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
        let embeddings = random_values(prompt_len * HIDDEN_DIM, &mut seed);
        let mut hidden = embeddings.clone();
        let mut cache = KvCache::new(2, KV_DIM);
        transformer.forward(&mut hidden, prompt_len, 0, &mut cache);
        let expected = output_head.logits(&hidden[(prompt_len - 1) * HIDDEN_DIM..]);

        let (mut state, actual) =
            prefill(&forward, &transformer, &output_head, &embeddings, capacity);
        assert_eq!(state.len(), prompt_len);
        let max_abs = max_abs_difference(&actual, &expected);
        eprintln!("Metal prefill vs per-op: max abs logit difference = {max_abs:.9e}");
        assert!(max_abs <= 1e-5, "prefill logits differ by {max_abs}");
        for (layer, (gpu, cpu)) in state.caches.iter().zip(cache.layers()).enumerate() {
            let keys = max_abs_difference(shared_prefix(gpu.keys(), cpu.keys().len()), cpu.keys());
            let values = max_abs_difference(
                shared_prefix(gpu.values(), cpu.values().len()),
                cpu.values(),
            );
            eprintln!("layer {layer} KV vs per-op: keys {keys:.9e}, values {values:.9e}");
            assert!(keys <= 1e-5 && values <= 1e-5);
        }

        // Include a second token to exercise buffer reuse and the last capacity position.
        for start_pos in prompt_len..capacity {
            let embedding = random_values(HIDDEN_DIM, &mut seed);
            let mut hidden = embedding.clone();
            transformer.forward(&mut hidden, 1, start_pos, &mut cache);
            let expected = output_head.logits(&hidden);
            let actual = forward
                .decode(&transformer, &output_head, &mut state, &embedding)
                .unwrap();
            let max_abs = max_abs_difference(&actual, &expected);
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
