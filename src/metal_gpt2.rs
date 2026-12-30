//! GPT-2 prefill, decode, and continuation scoring with one GPU submission per call.
//! Embeddings stay on the CPU; matrices, normalization parameters, and biases live on Metal.

use crate::gpt2::{Gpt2, LayerNorm};
use crate::metal_kernels::{MetalKernels, MetalLayerCache};
use crate::metal_matmul::MetalMatmul;
use crate::output_head::{LogitRows, OutputHead};
use crate::weights::Weights;
use metal::{Buffer, BufferRef, ComputeCommandEncoderRef, MTLCommandBufferStatus};
use std::mem;

struct MetalLayerNorm {
    weight: Buffer,
    bias: Buffer,
    eps: f32,
}

impl MetalLayerNorm {
    fn new(matmul: &MetalMatmul, norm: LayerNorm) -> Self {
        let (weight, bias, eps) = norm.metal_parts();
        Self {
            weight: matmul.create_buffer(weight),
            bias: matmul.create_buffer(bias),
            eps,
        }
    }
}

struct MetalBlock {
    attn_norm: MetalLayerNorm,
    qkv: [(Weights, Buffer); 3],
    attn_output: Weights,
    attn_output_bias: Buffer,
    ffn_norm: MetalLayerNorm,
    ffn_up: Weights,
    ffn_up_bias: Buffer,
    ffn_down: Weights,
    ffn_down_bias: Buffer,
}

pub(crate) struct MetalGpt2 {
    matmul: &'static MetalMatmul,
    kernels: MetalKernels,
    blocks: Vec<MetalBlock>,
    final_norm: MetalLayerNorm,
    position_embedding: Vec<f32>,
    hidden_dim: usize,
    intermediate_size: usize,
    num_heads: usize,
    head_dim: usize,
    pub(crate) context_length: usize,
}

struct Activations {
    rows: usize,
    hidden: Buffer,
    projection: Buffer,
    normed: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn_out: Buffer,
    up: Buffer,
}

/// Per-prompt shared storage. Truncation changes only the initialized KV prefix length.
pub(crate) struct MetalGpt2State {
    activations: Activations,
    logits: Buffer,
    caches: Vec<MetalLayerCache>,
    capacity: usize,
    len: usize,
}

impl MetalGpt2State {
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

impl MetalGpt2 {
    /// Takes ownership so CPU copies of Metal matrices, norms, and biases can be dropped.
    /// The loader has already uploaded matrices, requantizing compatible ones to Q8_0.
    pub(crate) fn new(matmul: &'static MetalMatmul, gpt2: Gpt2) -> Result<Self, String> {
        let hidden_dim = gpt2.hidden_dim;
        let first = gpt2
            .blocks
            .first()
            .expect("GPT-2 must have at least one layer");
        let num_heads = first.num_heads;
        let intermediate_size = first.intermediate_size;
        let head_dim = hidden_dim / num_heads;
        let kernels = MetalKernels::new(matmul.device(), head_dim)?;
        let blocks = gpt2
            .blocks
            .into_iter()
            .map(|block| {
                assert_eq!(block.hidden_dim, hidden_dim);
                assert_eq!(block.num_heads, num_heads);
                assert_eq!(block.intermediate_size, intermediate_size);
                for weight in block.qkv.iter().map(|(weight, _)| weight).chain([
                    &block.attn_output,
                    &block.ffn_up,
                    &block.ffn_down,
                ]) {
                    assert!(
                        weight.is_metal(),
                        "GPT-2 Metal forward requires Metal matrices"
                    );
                }
                MetalBlock {
                    attn_norm: MetalLayerNorm::new(matmul, block.attn_norm),
                    qkv: block
                        .qkv
                        .map(|(weight, bias)| (weight, matmul.create_buffer(&bias))),
                    attn_output: block.attn_output,
                    attn_output_bias: matmul.create_buffer(&block.attn_output_bias),
                    ffn_norm: MetalLayerNorm::new(matmul, block.ffn_norm),
                    ffn_up: block.ffn_up,
                    ffn_up_bias: matmul.create_buffer(&block.ffn_up_bias),
                    ffn_down: block.ffn_down,
                    ffn_down_bias: matmul.create_buffer(&block.ffn_down_bias),
                }
            })
            .collect();
        Ok(Self {
            matmul,
            kernels,
            blocks,
            final_norm: MetalLayerNorm::new(matmul, gpt2.final_norm),
            position_embedding: gpt2.position_embedding,
            hidden_dim,
            intermediate_size,
            num_heads,
            head_dim,
            context_length: gpt2.context_length,
        })
    }

    fn activations(&self, rows: usize) -> Activations {
        let scratch = |width| {
            self.matmul
                .create_scratch_buffer(rows.checked_mul(width).unwrap())
        };
        Activations {
            rows,
            hidden: scratch(self.hidden_dim),
            projection: scratch(self.hidden_dim),
            normed: scratch(self.hidden_dim),
            q: scratch(self.hidden_dim),
            k: scratch(self.hidden_dim),
            v: scratch(self.hidden_dim),
            attn_out: scratch(self.hidden_dim),
            up: scratch(self.intermediate_size),
        }
    }

    pub(crate) fn new_state(&self, capacity: usize) -> MetalGpt2State {
        assert!(capacity > 0 && capacity <= self.context_length);
        MetalGpt2State {
            activations: self.activations(1),
            // The output vocabulary is supplied by OutputHead on the first forward call.
            logits: self.matmul.create_scratch_buffer(1),
            caches: (0..self.blocks.len())
                .map(|_| MetalLayerCache::new(self.matmul.device(), capacity, self.hidden_dim))
                .collect(),
            capacity,
            len: 0,
        }
    }

    /// Appends any number of rows at the current cache length. Only logits cross back
    /// to the CPU; every transformer operation is encoded into one command buffer.
    pub(crate) fn forward(
        &self,
        output_head: &OutputHead,
        state: &mut MetalGpt2State,
        embeddings: &[f32],
        output_rows: LogitRows,
    ) -> Vec<f32> {
        assert!(!embeddings.is_empty());
        assert_eq!(embeddings.len() % self.hidden_dim, 0);
        let rows = embeddings.len() / self.hidden_dim;
        assert!(
            state.len <= self.context_length && rows <= self.context_length - state.len,
            "GPT-2 context length {} exceeded: start_pos={}, seq_len={rows}",
            self.context_length,
            state.len
        );
        assert!(
            rows <= state.capacity - state.len,
            "Metal GPT-2 decode capacity exceeded"
        );
        let (weight, vocab_size, hidden_dim) = output_head.metal_parts();
        assert_eq!(hidden_dim, self.hidden_dim);
        let output_count = match output_rows {
            LogitRows::Last => 1,
            LogitRows::All => rows,
        };
        let logit_count = output_count.checked_mul(vocab_size).unwrap();
        if state.logits.length() < (logit_count * mem::size_of::<f32>()) as u64 {
            state.logits = self.matmul.create_scratch_buffer(logit_count);
        }
        if rows > state.activations.rows {
            state.activations = self.activations(rows);
        }
        let a = &state.activations;
        let offset = state.len * self.hidden_dim;
        let positions = &self.position_embedding[offset..offset + embeddings.len()];
        // This state is exclusively borrowed and the previous submission has completed.
        let input = unsafe {
            std::slice::from_raw_parts_mut(a.hidden.contents().cast::<f32>(), embeddings.len())
        };
        for ((output, &token), &position) in input.iter_mut().zip(embeddings).zip(positions) {
            *output = token + position;
        }

        objc::rc::autoreleasepool(|| {
            let commands = self.matmul.command_queue().new_command_buffer();
            let encoder = commands.new_compute_command_encoder();
            self.encode_layers(encoder, a, &state.caches, rows, state.len);
            if matches!(output_rows, LogitRows::Last) && rows > 1 {
                encoder.end_encoding();
                let blit = commands.new_blit_command_encoder();
                let row_bytes = (self.hidden_dim * mem::size_of::<f32>()) as u64;
                blit.copy_from_buffer(
                    &a.hidden,
                    (rows - 1) as u64 * row_bytes,
                    &a.projection,
                    0,
                    row_bytes,
                );
                blit.end_encoding();
                let encoder = commands.new_compute_command_encoder();
                self.encode_output(
                    encoder,
                    &a.projection,
                    &a.normed,
                    weight,
                    &state.logits,
                    output_count,
                    vocab_size,
                );
                encoder.end_encoding();
            } else {
                self.encode_output(
                    encoder,
                    &a.hidden,
                    &a.normed,
                    weight,
                    &state.logits,
                    output_count,
                    vocab_size,
                );
                encoder.end_encoding();
            }
            commands.commit();
            commands.wait_until_completed();
            assert_eq!(
                commands.status(),
                MTLCommandBufferStatus::Completed,
                "Metal GPT-2 command buffer failed"
            );
        });
        state.len += rows;
        // Shared output is read only after the completion wait.
        unsafe { std::slice::from_raw_parts(state.logits.contents().cast::<f32>(), logit_count) }
            .to_vec()
    }

    fn encode_layers(
        &self,
        encoder: &ComputeCommandEncoderRef,
        a: &Activations,
        caches: &[MetalLayerCache],
        rows: usize,
        start_pos: usize,
    ) {
        let hidden = self.hidden_dim;
        for (block, cache) in self.blocks.iter().zip(caches) {
            let norm = &block.attn_norm;
            self.kernels.encode_layernorm(
                encoder,
                &a.hidden,
                &norm.weight,
                &norm.bias,
                &a.normed,
                rows,
                hidden,
                norm.eps,
            );
            let projections = [&a.q, &a.k, &a.v];
            if rows != 1
                || !self.matmul.encode_qkv_q8(
                    encoder,
                    &a.normed,
                    block.qkv.each_ref().map(|(weight, _)| weight),
                    projections.map(|buffer| buffer.as_ref()),
                    hidden,
                    hidden,
                    hidden,
                )
            {
                for ((weight, _), output) in block.qkv.iter().zip(projections) {
                    self.matmul
                        .encode_matmul(encoder, &a.normed, weight, output, rows, hidden, hidden);
                }
            }
            for ((_, bias), output) in block.qkv.iter().zip(projections) {
                self.kernels
                    .encode_bias_add(encoder, output, bias, rows, hidden);
            }
            self.kernels
                .encode_kv_append(encoder, &a.k, &a.v, cache, start_pos, rows);
            self.kernels.encode_attention(
                encoder,
                &a.q,
                cache,
                &a.attn_out,
                rows,
                start_pos,
                self.num_heads,
                self.head_dim,
            );
            self.matmul.encode_matmul(
                encoder,
                &a.attn_out,
                &block.attn_output,
                &a.projection,
                rows,
                hidden,
                hidden,
            );
            self.kernels.encode_bias_add(
                encoder,
                &a.projection,
                &block.attn_output_bias,
                rows,
                hidden,
            );
            self.kernels
                .encode_residual_add(encoder, &a.projection, &a.hidden, rows * hidden);

            let norm = &block.ffn_norm;
            self.kernels.encode_layernorm(
                encoder,
                &a.projection,
                &norm.weight,
                &norm.bias,
                &a.normed,
                rows,
                hidden,
                norm.eps,
            );
            self.matmul.encode_matmul(
                encoder,
                &a.normed,
                &block.ffn_up,
                &a.up,
                rows,
                self.intermediate_size,
                hidden,
            );
            self.kernels.encode_bias_add(
                encoder,
                &a.up,
                &block.ffn_up_bias,
                rows,
                self.intermediate_size,
            );
            self.kernels
                .encode_gelu(encoder, &a.up, rows * self.intermediate_size);
            self.matmul.encode_matmul(
                encoder,
                &a.up,
                &block.ffn_down,
                &a.hidden,
                rows,
                hidden,
                self.intermediate_size,
            );
            self.kernels
                .encode_bias_add(encoder, &a.hidden, &block.ffn_down_bias, rows, hidden);
            self.kernels
                .encode_residual_add(encoder, &a.hidden, &a.projection, rows * hidden);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_output(
        &self,
        encoder: &ComputeCommandEncoderRef,
        input: &BufferRef,
        normed: &BufferRef,
        weight: &Weights,
        logits: &BufferRef,
        rows: usize,
        vocab_size: usize,
    ) {
        let norm = &self.final_norm;
        self.kernels.encode_layernorm(
            encoder,
            input,
            &norm.weight,
            &norm.bias,
            normed,
            rows,
            self.hidden_dim,
            norm.eps,
        );
        self.matmul.encode_matmul(
            encoder,
            normed,
            weight,
            logits,
            rows,
            vocab_size,
            self.hidden_dim,
        );
    }
}
