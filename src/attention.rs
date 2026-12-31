use crate::kv_cache::LayerCache;
use crate::matmul::matmul;
use crate::rmsnorm::RmsNorm;
use crate::weights::Weights;

pub struct Attention {
    wq: Weights,
    wk: Weights,
    wv: Weights,
    wo: Weights,
    q_norm: Option<RmsNorm>,
    k_norm: Option<RmsNorm>,
    hidden_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
}

impl Attention {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        wq: Weights,
        wk: Weights,
        wv: Weights,
        wo: Weights,
        q_norm: Option<RmsNorm>,
        k_norm: Option<RmsNorm>,
        hidden_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
    ) -> Self {
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        assert_eq!(wq.len(), q_dim * hidden_dim);
        assert_eq!(wk.len(), kv_dim * hidden_dim);
        assert_eq!(wv.len(), kv_dim * hidden_dim);
        assert_eq!(wo.len(), hidden_dim * q_dim);

        Self {
            wq,
            wk,
            wv,
            wo,
            q_norm,
            k_norm,
            hidden_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn projection_weights(&self) -> [&Weights; 4] {
        [&self.wq, &self.wk, &self.wv, &self.wo]
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn qk_norms(&self) -> [Option<&RmsNorm>; 2] {
        [self.q_norm.as_ref(), self.k_norm.as_ref()]
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn dimensions(&self) -> (usize, usize, usize, usize) {
        (
            self.hidden_dim,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
        )
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn rope_theta(&self) -> f32 {
        self.rope_theta
    }

    pub fn forward(
        &self,
        x: &[f32],
        seq_len: usize,
        start_pos: usize,
        cache: &mut LayerCache,
    ) -> Vec<f32> {
        let hidden_dim = self.hidden_dim;
        let q_dim = self.num_q_heads * self.head_dim;
        let kv_dim = self.num_kv_heads * self.head_dim;
        assert_eq!(x.len(), seq_len * hidden_dim);
        assert_eq!(cache.len(), start_pos);

        let mut queries = matmul(x, &self.wq, q_dim, hidden_dim);
        let mut new_keys = matmul(x, &self.wk, kv_dim, hidden_dim);
        let new_values = matmul(x, &self.wv, kv_dim, hidden_dim);

        for pos in 0..seq_len {
            let query = &mut queries[pos * q_dim..(pos + 1) * q_dim];
            let key = &mut new_keys[pos * kv_dim..(pos + 1) * kv_dim];

            if let Some(ref norm) = self.q_norm {
                for head in query.chunks_exact_mut(self.head_dim) {
                    norm.forward(head);
                }
            }
            if let Some(ref norm) = self.k_norm {
                for head in key.chunks_exact_mut(self.head_dim) {
                    norm.forward(head);
                }
            }

            apply_rope(query, self.head_dim, start_pos + pos, self.rope_theta);
            apply_rope(key, self.head_dim, start_pos + pos, self.rope_theta);
        }

        cache.append(&new_keys, &new_values, seq_len);
        let head_outputs = scaled_dot_product_attention(
            &queries,
            cache,
            seq_len,
            start_pos,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
        );
        matmul(&head_outputs, &self.wo, hidden_dim, q_dim)
    }
}

/// Causal scaled dot-product attention over the keys and values already in the cache.
pub(crate) fn scaled_dot_product_attention(
    queries: &[f32],
    cache: &LayerCache,
    seq_len: usize,
    start_pos: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let cached_len = cache.len();
    let keys = cache.keys();
    let values = cache.values();
    let mut head_outputs = vec![0.0; seq_len * q_dim];
    let scale = (head_dim as f32).sqrt();

    for pos in 0..seq_len {
        let head_outputs_row = &mut head_outputs[pos * q_dim..(pos + 1) * q_dim];

        for q_head in 0..num_q_heads {
            let kv_head = q_head * num_kv_heads / num_q_heads;
            let q_start = pos * q_dim + q_head * head_dim;
            let mut scores = vec![f32::NEG_INFINITY; cached_len];
            let max_key_pos = start_pos + pos;

            for (key_pos, score) in scores.iter_mut().enumerate().take(max_key_pos + 1) {
                let k_start = key_pos * kv_dim + kv_head * head_dim;
                let dot = (0..head_dim)
                    .map(|dim| queries[q_start + dim] * keys[k_start + dim])
                    .sum::<f32>();
                *score = dot / scale;
            }
            crate::fp_noise::perturb(&mut scores);

            softmax(&mut scores);
            crate::fp_noise::perturb(&mut scores);

            let out_start = q_head * head_dim;
            for (key_pos, score) in scores.iter().enumerate() {
                let v_start = key_pos * kv_dim + kv_head * head_dim;

                for dim in 0..head_dim {
                    head_outputs_row[out_start + dim] += score * values[v_start + dim];
                }
            }
        }
    }

    crate::fp_noise::perturb(&mut head_outputs);
    head_outputs
}

/// Compute one RoPE cosine/sine pair consistently for CPU attention and GPU tables.
#[inline(never)]
pub fn rope_cos_sin(pos: usize, i: usize, head_dim: usize, theta: f32) -> (f32, f32) {
    let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
    let angle = pos as f32 * freq;
    (angle.cos(), angle.sin())
}

fn apply_rope(q_or_k: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    assert_eq!(q_or_k.len() % head_dim, 0);
    assert_eq!(head_dim % 2, 0);

    let half = head_dim / 2;
    for head in q_or_k.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let (cos, sin) = rope_cos_sin(pos, i, head_dim, theta);
            let x0 = head[i];
            let x1 = head[i + half];

            head[i] = x0 * cos - x1 * sin;
            head[i + half] = x1 * cos + x0 * sin;
        }
    }
    crate::fp_noise::perturb(q_or_k);
}

fn softmax(scores: &mut [f32]) {
    let max = scores
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, |acc, score| acc.max(score));
    let mut sum = 0.0;

    for score in scores.iter_mut() {
        *score = (*score - max).exp();
        sum += *score;
    }

    for score in scores {
        *score /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::LayerCache;
    use crate::rmsnorm::RmsNorm;

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 1e-5,
            "expected {actual} to be close to {expected}"
        );
    }

    fn assert_vec_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());

        for (actual, expected) in actual.iter().zip(expected) {
            assert_close(*actual, *expected);
        }
    }

    fn identity_weight(size: usize) -> Weights {
        let mut weight = vec![0.0; size * size];
        for i in 0..size {
            weight[i * size + i] = 1.0;
        }
        Weights::F32(weight)
    }

    fn head_norm(weight: Vec<f32>) -> RmsNorm {
        RmsNorm::new(weight, 1e-6)
    }

    fn unit_head_norm(head_dim: usize) -> Option<RmsNorm> {
        Some(head_norm(vec![1.0; head_dim]))
    }

    #[test]
    fn apply_rope_at_position_zero_is_identity() {
        let mut values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        apply_rope(&mut values, 4, 0, 10.0);

        assert_vec_close(&values, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn apply_rope_rotates_at_nonzero_position() {
        let mut values = vec![1.0, 0.0, 0.0, 1.0];
        let theta = 10.0_f32;
        let angle_0 = 1.0_f32;
        let angle_1 = 1.0 / theta.sqrt();

        apply_rope(&mut values, 4, 1, theta);

        assert_vec_close(
            &values,
            &[angle_0.cos(), -angle_1.sin(), angle_0.sin(), angle_1.cos()],
        );
    }

    #[test]
    fn softmax_produces_valid_distribution() {
        let mut scores = vec![1.0, 2.0, 3.0];

        softmax(&mut scores);

        assert_close(scores.iter().sum(), 1.0);
        assert!(scores[0] < scores[1]);
        assert!(scores[1] < scores[2]);
    }

    #[test]
    fn softmax_handles_large_values() {
        let mut scores = vec![1000.0, 1001.0, 1002.0];

        softmax(&mut scores);

        assert!(scores.iter().all(|score| score.is_finite()));
        assert_close(scores.iter().sum(), 1.0);
    }

    #[test]
    fn forward_single_token_identity_weights() {
        let hidden_dim = 8;
        let attention = Attention::new(
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            unit_head_norm(4),
            unit_head_norm(4),
            hidden_dim,
            2,
            2,
            4,
            10.0,
        );
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut cache = LayerCache::new(hidden_dim);

        let output = attention.forward(&x, 1, 0, &mut cache);

        assert_vec_close(&output, &x);
    }

    #[test]
    fn forward_causal_mask() {
        let hidden_dim = 8;
        let attention = Attention::new(
            vec![0.0; hidden_dim * hidden_dim].into(),
            vec![0.0; hidden_dim * hidden_dim].into(),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            unit_head_norm(4),
            unit_head_norm(4),
            hidden_dim,
            2,
            2,
            4,
            10.0,
        );
        let x = vec![
            2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0,
        ];
        let mut cache = LayerCache::new(hidden_dim);

        let output = attention.forward(&x, 2, 0, &mut cache);

        assert_vec_close(&output[..hidden_dim], &x[..hidden_dim]);
        assert_vec_close(
            &output[hidden_dim..],
            &[3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0],
        );
    }

    #[test]
    fn forward_with_hidden_dim_smaller_than_q_dim() {
        let hidden_dim = 4;
        let num_q_heads = 2;
        let num_kv_heads = 2;
        let head_dim = 4;
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let mut wv = vec![0.0; kv_dim * hidden_dim];
        let mut wo = vec![0.0; hidden_dim * q_dim];

        for dim in 0..hidden_dim {
            wv[dim * hidden_dim + dim] = 1.0;
            wo[dim * q_dim + dim] = 1.0;
        }

        let attention = Attention::new(
            vec![0.0; q_dim * hidden_dim].into(),
            vec![0.0; kv_dim * hidden_dim].into(),
            wv.into(),
            wo.into(),
            unit_head_norm(head_dim),
            unit_head_norm(head_dim),
            hidden_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            10.0,
        );
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut cache = LayerCache::new(kv_dim);

        let output = attention.forward(&x, 2, 0, &mut cache);

        assert_eq!(output.len(), 2 * hidden_dim);
        assert_vec_close(&output, &[1.0, 2.0, 3.0, 4.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn forward_gqa_shares_kv_heads() {
        let hidden_dim = 16;
        let kv_dim = 8;
        let attention = Attention::new(
            vec![0.0; hidden_dim * hidden_dim].into(),
            vec![0.0; kv_dim * hidden_dim].into(),
            vec![0.0; kv_dim * hidden_dim].into(),
            vec![0.0; hidden_dim * hidden_dim].into(),
            unit_head_norm(4),
            unit_head_norm(4),
            hidden_dim,
            4,
            2,
            4,
            10.0,
        );
        let x = vec![1.0; hidden_dim * 3];
        let mut cache = LayerCache::new(kv_dim);

        let output = attention.forward(&x, 3, 0, &mut cache);

        assert_eq!(output.len(), hidden_dim * 3);
    }

    #[test]
    fn forward_without_qk_norm() {
        let hidden_dim = 8;
        let attention = Attention::new(
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            None,
            None,
            hidden_dim,
            2,
            2,
            4,
            10.0,
        );
        let x = vec![1.0, 0.5, -1.0, 2.0, 0.25, -0.5, 1.5, -2.0];
        let mut cache = LayerCache::new(hidden_dim);

        let output = attention.forward(&x, 1, 0, &mut cache);

        assert_eq!(output.len(), hidden_dim);
        assert!(output.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn forward_with_kv_cache_incremental() {
        let hidden_dim = 8;
        let attention = Attention::new(
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            unit_head_norm(4),
            unit_head_norm(4),
            hidden_dim,
            2,
            2,
            4,
            10.0,
        );
        let x = vec![
            1.0, 0.5, -1.0, 2.0, 0.25, -0.5, 1.5, -2.0, -0.75, 1.25, 0.0, 0.5, 2.0, -1.0, 0.75,
            -0.25, 0.3, -1.5, 1.2, 0.8, -0.4, 2.5, -0.9, 1.1,
        ];
        let mut full_cache = LayerCache::new(hidden_dim);
        let full_output = attention.forward(&x, 3, 0, &mut full_cache);

        for prefix_len in [1, 2] {
            let mut incremental_cache = LayerCache::new(hidden_dim);
            let _ = attention.forward(
                &x[..prefix_len * hidden_dim],
                prefix_len,
                0,
                &mut incremental_cache,
            );
            let incremental_output = attention.forward(
                &x[prefix_len * hidden_dim..],
                3 - prefix_len,
                prefix_len,
                &mut incremental_cache,
            );

            assert_vec_close(&incremental_output, &full_output[prefix_len * hidden_dim..]);
        }
    }

    #[test]
    fn qk_norm_is_applied_per_head() {
        let hidden_dim = 8;
        let head_dim = 4;
        let input = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let k_norm_weight = vec![1.0, 2.0, 3.0, 4.0];
        let mut base_cache = LayerCache::new(hidden_dim);
        let base_attention = Attention::new(
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            Some(head_norm(vec![1.0; head_dim])),
            Some(head_norm(k_norm_weight.clone())),
            hidden_dim,
            2,
            2,
            head_dim,
            10.0,
        );
        let base_output = base_attention.forward(&input, 2, 0, &mut base_cache);

        let mut scaled_cache = LayerCache::new(hidden_dim);
        let scaled_attention = Attention::new(
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            identity_weight(hidden_dim),
            Some(head_norm(vec![2.0; head_dim])),
            Some(head_norm(k_norm_weight)),
            hidden_dim,
            2,
            2,
            head_dim,
            10.0,
        );
        let scaled_output = scaled_attention.forward(&input, 2, 0, &mut scaled_cache);

        assert!(scaled_output[hidden_dim] > base_output[hidden_dim] + 0.1);

        let second_key_rms = ((3.0 * 3.0 + 1.0) / head_dim as f32 + 1e-6).sqrt();
        let norm_0 = 3.0 / second_key_rms;
        let norm_2 = 0.0 / second_key_rms * 3.0;
        let expected_first = norm_0 * 1.0_f32.cos() - norm_2 * 1.0_f32.sin();
        assert_close(scaled_cache.keys()[hidden_dim], expected_first);
    }
}
