use crate::attention::scaled_dot_product_attention;
use crate::kv_cache::{KvCache, LayerCache};
use crate::matmul::matmul;
use crate::weights::Weights;

pub(crate) struct LayerNorm {
    weight: Vec<f32>,
    bias: Vec<f32>,
    eps: f32,
}

impl LayerNorm {
    pub(crate) fn new(weight: Vec<f32>, bias: Vec<f32>, eps: f32) -> Self {
        Self { weight, bias, eps }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn metal_parts(&self) -> (&[f32], &[f32], f32) {
        (&self.weight, &self.bias, self.eps)
    }

    fn forward(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.weight.len());
        assert_eq!(x.len(), self.bias.len());
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        let variance = x
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f32>()
            / x.len() as f32;
        let factor = 1.0 / (variance + self.eps).sqrt();
        for ((value, weight), bias) in x.iter_mut().zip(&self.weight).zip(&self.bias) {
            *value = (*value - mean) * factor * weight + bias;
        }
        crate::fp_noise::perturb(x);
    }
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + ((2.0 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// GGUF stores the three projections as consecutive groups of output rows.
pub(crate) fn split_qkv(
    weight: &[f32],
    bias: &[f32],
    hidden_dim: usize,
) -> [(Vec<f32>, Vec<f32>); 3] {
    let matrix_len = hidden_dim * hidden_dim;
    std::array::from_fn(|i| {
        (
            weight[i * matrix_len..(i + 1) * matrix_len].to_vec(),
            bias[i * hidden_dim..(i + 1) * hidden_dim].to_vec(),
        )
    })
}

pub(crate) struct Gpt2Block {
    pub(crate) attn_norm: LayerNorm,
    pub(crate) qkv: [(Weights, Vec<f32>); 3],
    pub(crate) attn_output: Weights,
    pub(crate) attn_output_bias: Vec<f32>,
    pub(crate) ffn_norm: LayerNorm,
    pub(crate) ffn_up: Weights,
    pub(crate) ffn_up_bias: Vec<f32>,
    pub(crate) ffn_down: Weights,
    pub(crate) ffn_down_bias: Vec<f32>,
    pub(crate) hidden_dim: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) num_heads: usize,
}

impl Gpt2Block {
    fn forward(&self, x: &mut [f32], seq_len: usize, start_pos: usize, cache: &mut LayerCache) {
        let hidden = self.hidden_dim;
        assert_eq!(cache.len(), start_pos);
        let residual = x.to_vec();
        for row in x.chunks_exact_mut(hidden) {
            self.attn_norm.forward(row);
        }
        let [queries, keys, values] = self.qkv.each_ref().map(|(weight, bias)| {
            let mut projection = matmul(x, weight, hidden, hidden);
            add_bias(&mut projection, bias);
            projection
        });
        cache.append(&keys, &values, seq_len);
        let attended = scaled_dot_product_attention(
            &queries,
            cache,
            seq_len,
            start_pos,
            self.num_heads,
            self.num_heads,
            hidden / self.num_heads,
        );
        let mut attention = matmul(&attended, &self.attn_output, hidden, hidden);
        add_bias(&mut attention, &self.attn_output_bias);
        for ((value, residual), attention) in x.iter_mut().zip(residual).zip(attention) {
            *value = residual + attention;
        }
        crate::fp_noise::perturb(x);

        let residual = x.to_vec();
        for row in x.chunks_exact_mut(hidden) {
            self.ffn_norm.forward(row);
        }
        let mut up = matmul(x, &self.ffn_up, self.intermediate_size, hidden);
        add_bias(&mut up, &self.ffn_up_bias);
        for value in &mut up {
            *value = gelu(*value);
        }
        crate::fp_noise::perturb(&mut up);
        let mut down = matmul(&up, &self.ffn_down, hidden, self.intermediate_size);
        add_bias(&mut down, &self.ffn_down_bias);
        for ((value, residual), down) in x.iter_mut().zip(residual).zip(down) {
            *value = residual + down;
        }
        crate::fp_noise::perturb(x);
    }
}

fn add_bias(values: &mut [f32], bias: &[f32]) {
    for row in values.chunks_exact_mut(bias.len()) {
        for (value, bias) in row.iter_mut().zip(bias) {
            *value += bias;
        }
    }
    crate::fp_noise::perturb(values);
}

pub(crate) struct Gpt2 {
    pub(crate) position_embedding: Vec<f32>,
    pub(crate) blocks: Vec<Gpt2Block>,
    pub(crate) final_norm: LayerNorm,
    pub(crate) hidden_dim: usize,
    pub(crate) context_length: usize,
}

impl Gpt2 {
    pub(crate) fn forward(
        &self,
        x: &mut [f32],
        seq_len: usize,
        start_pos: usize,
        cache: &mut KvCache,
    ) {
        assert!(
            start_pos <= self.context_length && seq_len <= self.context_length - start_pos,
            "GPT-2 context length {} exceeded: start_pos={start_pos}, seq_len={seq_len}",
            self.context_length
        );
        assert_eq!(x.len(), seq_len * self.hidden_dim);
        for (pos, row) in x.chunks_exact_mut(self.hidden_dim).enumerate() {
            let offset = (start_pos + pos) * self.hidden_dim;
            for (value, position) in row
                .iter_mut()
                .zip(&self.position_embedding[offset..offset + self.hidden_dim])
            {
                *value += position;
            }
        }
        crate::fp_noise::perturb(x);
        for (index, block) in self.blocks.iter().enumerate() {
            block.forward(x, seq_len, start_pos, cache.layer_mut(index));
        }
        for row in x.chunks_exact_mut(self.hidden_dim) {
            self.final_norm.forward(row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (&a, &e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-6, "{a} != {e}");
        }
    }

    #[test]
    fn layer_norm_centers_scales_and_adds_bias() {
        let norm = LayerNorm::new(vec![2.0, 0.5, -1.0, 3.0], vec![0.1, -0.2, 0.3, 0.4], 1e-5);
        let mut x = [1.0, 2.0, 3.0, 4.0];
        norm.forward(&mut x);
        let factor = 1.0 / 1.25001_f32.sqrt();
        assert_close(
            &x,
            &[
                -3.0 * factor + 0.1,
                -0.25 * factor - 0.2,
                -0.5 * factor + 0.3,
                4.5 * factor + 0.4,
            ],
        );
    }

    #[test]
    fn layer_norm_constant_input_returns_bias() {
        let norm = LayerNorm::new(vec![2.0, -3.0], vec![0.25, -0.5], 1e-5);
        let mut x = [7.0, 7.0];
        norm.forward(&mut x);
        assert_eq!(x, [0.25, -0.5]);
    }

    #[test]
    fn gelu_matches_known_tanh_values() {
        for (x, expected) in [
            (0.0, 0.0),
            (1.0, 0.841192),
            (-1.0, -0.158808),
            (2.0, 1.9545977),
            (-2.0, -0.0454023),
            (5.0, 4.9999995),
        ] {
            assert_close(&[gelu(x)], &[expected]);
        }
    }

    #[test]
    fn qkv_split_preserves_output_rows_and_biases() {
        let weight: Vec<_> = (0..12).map(|i| i as f32).collect();
        let bias = vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0];
        let [(q, qb), (k, kb), (v, vb)] = split_qkv(&weight, &bias, 2);
        assert_eq!(q, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(k, [4.0, 5.0, 6.0, 7.0]);
        assert_eq!(v, [8.0, 9.0, 10.0, 11.0]);
        assert_eq!(qb, [10.0, 11.0]);
        assert_eq!(kb, [20.0, 21.0]);
        assert_eq!(vb, [30.0, 31.0]);
    }

    fn position_network() -> Gpt2 {
        Gpt2 {
            position_embedding: vec![
                0.0, 1.0, 2.0, 3.0, 1.0, 0.0, -1.0, -2.0, 10.0, -20.0, 30.0, -40.0, -4.0, 3.0,
                -2.0, 1.0,
            ],
            blocks: vec![],
            final_norm: LayerNorm::new(vec![1.0; 4], vec![0.0; 4], 1e-5),
            hidden_dim: 4,
            context_length: 4,
        }
    }

    #[test]
    fn position_embeddings_use_start_pos_for_every_row() {
        let network = position_network();
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0];
        let mut expected = vec![11.0, -18.0, 33.0, -36.0, 0.0, 6.0, 0.0, 2.0];
        for row in expected.as_chunks_mut::<4>().0 {
            network.final_norm.forward(row);
        }
        network.forward(&mut x, 2, 2, &mut crate::kv_cache::KvCache::new(0, 4));
        assert_close(&x, &expected);
    }

    #[test]
    #[should_panic(expected = "GPT-2 context length")]
    fn forward_asserts_context_limit_clearly() {
        position_network().forward(
            &mut [0.0; 8],
            2,
            3,
            &mut crate::kv_cache::KvCache::new(0, 4),
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_all_row_logits_match_cpu_at_nonzero_positions_and_after_truncation() {
        use crate::metal_gpt2::MetalGpt2;
        use crate::output_head::{LogitRows, OutputHead};

        if metal::Device::system_default().is_none() {
            eprintln!("Metal device not available, skipping GPT-2 all-row logits test");
            return;
        }
        let metal = crate::matmul::get_metal_ref().expect("compile matmul pipelines");
        fn values(count: usize, salt: usize) -> Vec<f32> {
            (0..count)
                .map(|i| ((i * 17 + salt * 13 + i * i * 3) % 41) as f32 * 0.006 - 0.12)
                .collect()
        }
        let norm = |width| {
            LayerNorm::new(
                (0..width).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect(),
                values(width, 3),
                1e-5,
            )
        };
        for (hidden, intermediate) in [(64, 96), (10, 14)] {
            let build = |gpu| {
                let mut salt = 0;
                let mut matrix = |output, input: usize| {
                    salt += 1;
                    let values = values(output * input, salt);
                    let weight = if input.is_multiple_of(32) {
                        Weights::quantize_int8(&values, 32)
                    } else {
                        Weights::F32(values)
                    };
                    if gpu {
                        weight.to_metal(metal, input)
                    } else {
                        weight
                    }
                };
                let blocks = (0..2)
                    .map(|_| Gpt2Block {
                        attn_norm: norm(hidden),
                        qkv: std::array::from_fn(|i| (matrix(hidden, hidden), values(hidden, i))),
                        attn_output: matrix(hidden, hidden),
                        attn_output_bias: values(hidden, 4),
                        ffn_norm: norm(hidden),
                        ffn_up: matrix(intermediate, hidden),
                        ffn_up_bias: values(intermediate, 5),
                        ffn_down: matrix(hidden, intermediate),
                        ffn_down_bias: values(hidden, 6),
                        hidden_dim: hidden,
                        intermediate_size: intermediate,
                        num_heads: 2,
                    })
                    .collect();
                (
                    Gpt2 {
                        position_embedding: values(32 * hidden, 7),
                        blocks,
                        final_norm: norm(hidden),
                        hidden_dim: hidden,
                        context_length: 32,
                    },
                    OutputHead::new(matrix(37, hidden), 37, hidden),
                )
            };
            let (cpu, cpu_head) = build(false);
            let (gpu, gpu_head) = build(true);
            let forward = MetalGpt2::new(metal, gpu).unwrap();
            let mut state = forward.new_state(32);
            let mut cache = crate::kv_cache::KvCache::new(2, hidden);
            let mut maximum = 0.0_f32;
            for (start, rows) in [(0, 3), (3, 1), (4, 9), (13, 17)] {
                let embeddings = values(rows * hidden, start + 11);
                let mut expected_hidden = embeddings.clone();
                cpu.forward(&mut expected_hidden, rows, start, &mut cache);
                let expected = cpu_head.logits_for_rows(&expected_hidden);
                let actual = forward.forward(&gpu_head, &mut state, &embeddings, LogitRows::All);
                assert_eq!(actual.len(), rows * 37);
                for (&a, &e) in actual.iter().zip(&expected) {
                    assert!(a.is_finite() && e.is_finite());
                    maximum = maximum.max((a - e).abs());
                }
                assert_eq!(state.len(), start + rows);
                assert_eq!(state.capacity(), 32);
                state.truncate(start);
                let last = forward.forward(&gpu_head, &mut state, &embeddings, LogitRows::Last);
                for (&a, &e) in last.iter().zip(&expected[(rows - 1) * 37..]) {
                    assert!(a.is_finite() && e.is_finite());
                    maximum = maximum.max((a - e).abs());
                }
                state.truncate(start);
                assert_eq!(
                    forward.forward(&gpu_head, &mut state, &embeddings, LogitRows::All),
                    actual
                );
            }
            eprintln!(
                "GPT-2 Metal all-row/last-row logits width={hidden}: max |difference|={maximum:.9e}"
            );
            assert!(maximum <= 2e-5, "logit difference {maximum:e}");
            let embeddings = values(2 * hidden, 1);
            forward.forward(&gpu_head, &mut state, &embeddings, LogitRows::Last);
            assert_eq!(state.len(), 32);
            assert!(
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    forward.forward(&gpu_head, &mut state, &embeddings, LogitRows::All);
                }))
                .is_err()
            );
        }
    }
}
