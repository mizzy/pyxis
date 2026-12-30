#![cfg(target_os = "macos")]

use metal::{BufferRef, ComputeCommandEncoderRef, Device, MTLCommandBufferStatus};
use pyxis::attention::{Attention, rope_cos_sin};
use pyxis::ffn::Ffn;
use pyxis::kv_cache::LayerCache;
use pyxis::metal_kernels::{MetalKernels, MetalLayerCache, MetalRopeTable};
use pyxis::metal_matmul::MetalMatmul;
use pyxis::rmsnorm::RmsNorm;
use pyxis::weights::Weights;
use std::mem;

const Q_HEADS: usize = 16;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const Q_DIM: usize = Q_HEADS * HEAD_DIM;
const KV_DIM: usize = KV_HEADS * HEAD_DIM;
const EPS: f32 = 1e-6;
const THETA: f32 = 1_000_000.0;

fn context() -> Option<(MetalMatmul, MetalKernels)> {
    if Device::system_default().is_none() {
        eprintln!("Metal device not available, skipping test");
        return None;
    }
    // Shader compilation failures on a machine with Metal must fail, not silently skip.
    let metal = MetalMatmul::new().expect("compile matmul pipelines");
    let kernels = MetalKernels::new(metal.device(), HEAD_DIM).expect("compile decode pipelines");
    Some((metal, kernels))
}

fn submit(metal: &MetalMatmul, encode: impl FnOnce(&ComputeCommandEncoderRef)) {
    // Default serial encoder, hazard tracking, and retained references.
    let commands = metal.command_queue().new_command_buffer();
    let encoder = commands.new_compute_command_encoder();
    encode(encoder);
    encoder.end_encoding();
    commands.commit();
    commands.wait_until_completed();
    assert_eq!(commands.status(), MTLCommandBufferStatus::Completed);
}

fn read(buffer: &BufferRef, count: usize) -> Vec<f32> {
    assert!(buffer.length() >= (count * mem::size_of::<f32>()) as u64);
    // Every call follows GPU completion; all test buffers use shared storage.
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<f32>(), count) }.to_vec()
}

fn write(buffer: &BufferRef, values: &[f32]) {
    assert!(buffer.length() >= mem::size_of_val(values) as u64);
    // Only used before submitting work that accesses this buffer.
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), buffer.contents().cast(), values.len());
    }
}

fn random_values(count: usize, seed: &mut u64) -> Vec<f32> {
    (0..count)
        .map(|_| {
            *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((*seed >> 40) as u32) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
        })
        .collect()
}

fn assert_close(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    let mut max_abs = 0.0_f32;
    for (&a, &b) in actual.iter().zip(expected) {
        // Equal infinities represent causal masking. NaNs must fail the comparison.
        let difference = if a == b { 0.0 } else { (a - b).abs() };
        assert!(
            !difference.is_nan(),
            "{name}: NaN difference: actual={a}, expected={b}"
        );
        max_abs = max_abs.max(difference);
    }
    eprintln!("{name}: max abs difference = {max_abs:.9e}");
    assert!(max_abs <= tolerance, "{name}: {max_abs} > {tolerance}");
}

fn assert_bits(name: &str, actual: &[f32], expected: &[f32]) {
    assert_close(name, actual, expected, 0.0);
    for (index, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: bit mismatch at {index}");
    }
}

#[test]
fn layernorm_matches_cpu_for_random_constant_and_extreme_rows() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 127;
    for width in [1, 17, 32, 65, 768, 2049] {
        let rows = 6;
        let mut input = random_values(rows * width, &mut seed);
        input[..width].fill(0.0);
        input[width..2 * width].fill(100.0);
        input[2 * width..3 * width].fill(-100.0);
        for value in &mut input[3 * width..4 * width] {
            *value *= 10_000.0;
        }
        for value in &mut input[4 * width..5 * width] {
            *value *= 1e-4;
        }
        let weights = random_values(width, &mut seed);
        let biases = random_values(width, &mut seed);
        let expected: Vec<_> = input
            .chunks_exact(width)
            .flat_map(|row| {
                let mean = row.iter().sum::<f32>() / width as f32;
                let variance =
                    row.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / width as f32;
                let factor = 1.0 / (variance + EPS).sqrt();
                row.iter()
                    .zip(&weights)
                    .zip(&biases)
                    .map(move |((&x, &w), &b)| (x - mean) * factor * w + b)
            })
            .collect();
        let x = metal.create_buffer(&input);
        let weight = metal.create_buffer(&weights);
        let bias = metal.create_buffer(&biases);
        let output = metal.create_buffer(&vec![0.125; input.len() + 7]);
        submit(&metal, |encoder| {
            kernels.encode_layernorm(encoder, &x, &weight, &bias, &output, rows, width, EPS);
        });
        let actual = read(&output, input.len() + 7);
        assert_close(
            &format!("LayerNorm width={width}"),
            &actual[..input.len()],
            &expected,
            5e-5,
        );
        assert_bits("LayerNorm input", &read(&x, input.len()), &input);
        assert_bits("LayerNorm output tail", &actual[input.len()..], &[0.125; 7]);
        assert_bits("LayerNorm weight", &read(&weight, width), &weights);
        assert_bits("LayerNorm bias", &read(&bias, width), &biases);
    }
}

#[test]
fn bias_add_matches_cpu_for_multiple_rows_and_extreme_inputs() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 131;
    for width in [1, 17, 32, 65, 769] {
        let rows = 5;
        let mut input = random_values(rows * width, &mut seed);
        input[..width].fill(f32::MAX / 4.0);
        input[width..2 * width].fill(f32::MIN / 4.0);
        let biases = random_values(width, &mut seed);
        let expected: Vec<_> = input
            .iter()
            .enumerate()
            .map(|(i, x)| x + biases[i % width])
            .collect();
        let mut padded = input.clone();
        padded.extend([0.125; 7]);
        let values = metal.create_buffer(&padded);
        let bias = metal.create_buffer(&biases);
        submit(&metal, |encoder| {
            kernels.encode_bias_add(encoder, &values, &bias, rows, width);
        });
        let actual = read(&values, padded.len());
        assert_bits(
            &format!("bias add width={width}"),
            &actual[..input.len()],
            &expected,
        );
        assert_bits("bias add output tail", &actual[input.len()..], &[0.125; 7]);
        assert_bits("bias add bias", &read(&bias, width), &biases);
    }
}

#[test]
fn gelu_matches_cpu_and_saturates_at_large_magnitudes() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 137;
    for width in [17, 32, 65, 769] {
        let mut input = random_values(3 * width, &mut seed);
        for x in &mut input {
            *x *= 8.0;
        }
        input[..16].copy_from_slice(&[
            -100.0,
            -20.0,
            -10.0,
            -6.0,
            -3.0,
            -1.0,
            -0.0,
            0.0,
            1.0,
            3.0,
            6.0,
            10.0,
            20.0,
            100.0,
            f32::MIN,
            f32::MAX,
        ]);
        let expected: Vec<_> = input
            .iter()
            .map(|&x| {
                0.5 * x
                    * (1.0
                        + ((2.0 / std::f32::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
            })
            .collect();
        let mut padded = input.clone();
        padded.extend([0.125; 7]);
        let values = metal.create_buffer(&padded);
        submit(&metal, |encoder| {
            kernels.encode_gelu(encoder, &values, input.len())
        });
        let actual = read(&values, padded.len());
        assert_close(
            &format!("GELU width={width}"),
            &actual[..input.len()],
            &expected,
            2e-6,
        );
        assert_eq!(actual[0], 0.0);
        assert_eq!(actual[13], 100.0);
        assert_eq!(actual[14], 0.0);
        assert_eq!(actual[15], f32::MAX);
        assert_bits("GELU output tail", &actual[input.len()..], &[0.125; 7]);
    }
}

// T1 error bounds (plan-speed2.md section 4). u is the f32 unit roundoff and
// gamma(n) = n*u / (1 - n*u) bounds the relative error of summing n non-negative f32 terms,
// squares included, in any order. Kernels whose summation order differs from the CPU path are
// checked against an f64 reference within such a bound instead of bit for bit.
const UNIT_ROUNDOFF: f64 = f32::EPSILON as f64 / 2.0;

fn gamma(n: usize) -> f64 {
    let nu = n as f64 * UNIT_ROUNDOFF;
    nu / (1.0 - nu)
}

/// Relative error bound of an f32 RMSNorm output x * (factor * w), first order:
/// sum of squares gamma(n); mean, + eps: 2u; sqrt (correctly rounded, halves the relative
/// error of its argument): u; reciprocal: u; factor * w: u; x * (...): u; plus one u of slack
/// for second-order terms.
fn rmsnorm_relative_bound(width: usize) -> f64 {
    (gamma(width) + 2.0 * UNIT_ROUNDOFF) / 2.0 + 5.0 * UNIT_ROUNDOFF
}

fn rmsnorm_f64(row: &[f32], weight: &[f32], eps: f32) -> Vec<f64> {
    let sum: f64 = row.iter().map(|&x| x as f64 * x as f64).sum();
    let factor = 1.0 / (sum / row.len() as f64 + eps as f64).sqrt();
    row.iter()
        .zip(weight)
        .map(|(&x, &w)| x as f64 * (factor * w as f64))
        .collect()
}

fn assert_within_bound(name: &str, actual: &[f32], reference: &[f64], bound: &[f64]) {
    assert_eq!(actual.len(), reference.len());
    assert_eq!(actual.len(), bound.len());
    let mut worst = 0.0_f64;
    for (index, ((&a, &r), &b)) in actual.iter().zip(reference).zip(bound).enumerate() {
        let error = (a as f64 - r).abs();
        assert!(
            error <= b,
            "{name}: error {error:e} exceeds bound {b:e} at {index} (actual {a}, reference {r})"
        );
        if b > 0.0 {
            worst = worst.max(error / b);
        }
    }
    eprintln!("{name}: max error / bound = {worst:.3}");
}

fn attention_f64(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    num_rows: usize,
    start_pos: usize,
) -> (Vec<f64>, Vec<f64>) {
    let scale = (HEAD_DIM as f64).sqrt();
    let mut output = vec![0.0; num_rows * Q_DIM];
    let mut bound = vec![0.0; output.len()];
    for pos in 0..num_rows {
        let attended_len = start_pos + pos + 1;
        for q_head in 0..Q_HEADS {
            let kv_head = q_head * KV_HEADS / Q_HEADS;
            let q_start = pos * Q_DIM + q_head * HEAD_DIM;
            let mut scores = Vec::with_capacity(attended_len);
            let mut max_abs_products = 0.0_f64;
            for key_pos in 0..attended_len {
                let k_start = key_pos * KV_DIM + kv_head * HEAD_DIM;
                let mut dot = 0.0;
                let mut abs_products = 0.0;
                for dim in 0..HEAD_DIM {
                    let product = queries[q_start + dim] as f64 * keys[k_start + dim] as f64;
                    dot += product;
                    abs_products += product.abs();
                }
                scores.push(dot / scale);
                max_abs_products = max_abs_products.max(abs_products / scale);
            }
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let minimum = scores.iter().copied().fold(f64::INFINITY, f64::min);
            let probabilities: Vec<_> =
                scores.iter().map(|score| (score - maximum).exp()).collect();
            let sum: f64 = probabilities.iter().sum();

            // First order: B_d = sum_j p_j*|v_jd| * [2E + gamma(4t+4) + (2R+32t)u].
            // E = gamma(n+8)*max_j sum_d |q_d*k_jd|/sqrt(n) covers dot/scale roundoff;
            // score perturbations move probabilities relatively by <= 2E. With four groups,
            // t = ceil(L/4)+4 bounds update/merge depth; the two multiply/add chains give
            // gamma(4t+4). Exponent differences telescope over score range R, giving 2R*u.
            // c=32 budgets <=8u per precise::exp on both sides of normalization, division,
            // and first-order slack. These inputs keep all nonzero exp results normal.
            let score_error = gamma(HEAD_DIM + 8) * max_abs_products;
            let depth = attended_len.div_ceil(4) + 4;
            let relative = 2.0 * score_error
                + gamma(4 * depth + 4)
                + (2.0 * (maximum - minimum) + 32.0 * depth as f64) * UNIT_ROUNDOFF;
            for (key_pos, probability) in probabilities.iter().enumerate() {
                let probability = probability / sum;
                let v_start = key_pos * KV_DIM + kv_head * HEAD_DIM;
                for dim in 0..HEAD_DIM {
                    let index = q_start + dim;
                    let value = values[v_start + dim] as f64;
                    output[index] += probability * value;
                    bound[index] += probability * value.abs();
                }
            }
            for limit in &mut bound[q_start..q_start + HEAD_DIM] {
                *limit *= relative;
            }
        }
    }
    (output, bound)
}

#[test]
fn rmsnorm_within_f32_error_bound_per_row() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 11;
    for width in [1, 17, HEAD_DIM, 2048, 2049, 4096] {
        let mut input = random_values(3 * width, &mut seed);
        input[..width].fill(0.0);
        let weights: Vec<_> = random_values(width, &mut seed)
            .iter()
            .map(|x| x + 1.5)
            .collect();
        let reference: Vec<f64> = input
            .chunks_exact(width)
            .flat_map(|row| rmsnorm_f64(row, &weights, EPS))
            .collect();
        let relative = rmsnorm_relative_bound(width);
        let bound: Vec<f64> = reference.iter().map(|r| r.abs() * relative).collect();
        let values = metal.create_buffer(&input);
        let weight = metal.create_buffer(&weights);
        submit(&metal, |encoder| {
            kernels.encode_rmsnorm(encoder, &values, &weight, 3, width, EPS)
        });
        assert_within_bound(
            &format!("rmsnorm width={width}"),
            &read(&values, input.len()),
            &reference,
            &bound,
        );
    }
}

#[test]
fn qk_norm_rope_within_f32_error_bound_at_zero_and_nonzero_start() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 23;
    let capacity = 7;
    let rope = MetalRopeTable::new(metal.device(), capacity, HEAD_DIM, THETA);
    assert_eq!(rope.capacity(), capacity);
    assert_eq!(rope.head_dim(), HEAD_DIM);
    assert_eq!(
        rope.buffer().length(),
        (capacity * HEAD_DIM * mem::size_of::<f32>()) as u64
    );
    let mut expected_table = Vec::new();
    for pos in 0..capacity {
        for i in 0..HEAD_DIM / 2 {
            let (cos, sin) = rope_cos_sin(pos, i, HEAD_DIM, THETA);
            expected_table.extend([cos, sin]);
        }
    }
    assert_bits(
        "CPU RoPE table",
        &read(rope.buffer(), capacity * HEAD_DIM),
        &expected_table,
    );

    for num_heads in [Q_HEADS, KV_HEADS] {
        for start_pos in [0, 4] {
            for normalize in [true, false] {
                let num_rows = 3;
                let input = random_values(num_rows * num_heads * HEAD_DIM, &mut seed);
                let weights: Vec<_> = random_values(HEAD_DIM, &mut seed)
                    .iter()
                    .map(|x| x + 1.5)
                    .collect();
                // f64 reference with the same f32 cos/sin table. Each output is
                // x0 * c - x1 * s (or x1 * c + x0 * s): inputs with relative error e
                // (the RMSNorm bound, or 0), two products and one add give an error of at most
                // (|x0 c| + |x1 s|) (e + 2u).
                let normed: Vec<f64> = input
                    .as_chunks::<HEAD_DIM>()
                    .0
                    .iter()
                    .flat_map(|head| {
                        if normalize {
                            rmsnorm_f64(head, &weights, EPS)
                        } else {
                            head.iter().map(|&x| x as f64).collect()
                        }
                    })
                    .collect();
                let input_error = if normalize {
                    rmsnorm_relative_bound(HEAD_DIM)
                } else {
                    0.0
                };
                let half = HEAD_DIM / 2;
                let mut reference = vec![0.0; normed.len()];
                let mut bound = vec![0.0; normed.len()];
                for (head_index, head) in normed.as_chunks::<HEAD_DIM>().0.iter().enumerate() {
                    let pos = start_pos + head_index / num_heads;
                    let base = head_index * HEAD_DIM;
                    for i in 0..half {
                        let (cos, sin) = rope_cos_sin(pos, i, HEAD_DIM, THETA);
                        let (c, sn) = (cos as f64, sin as f64);
                        let (x0, x1) = (head[i], head[i + half]);
                        let magnitude = (x0 * c).abs() + (x1 * sn).abs();
                        let magnitude_2 = (x1 * c).abs() + (x0 * sn).abs();
                        reference[base + i] = x0 * c - x1 * sn;
                        reference[base + i + half] = x1 * c + x0 * sn;
                        bound[base + i] = magnitude * (input_error + 2.0 * UNIT_ROUNDOFF);
                        bound[base + i + half] = magnitude_2 * (input_error + 2.0 * UNIT_ROUNDOFF);
                    }
                }
                let values = metal.create_buffer(&input);
                let weight = metal.create_buffer(&weights);
                submit(&metal, |encoder| {
                    kernels.encode_qk_rmsnorm_rope(
                        encoder,
                        &values,
                        if normalize { Some(&weight) } else { None },
                        &rope,
                        num_rows,
                        num_heads,
                        start_pos,
                        EPS,
                    )
                });
                assert_within_bound(
                    &format!("Q/K norm+RoPE heads={num_heads} start={start_pos} norm={normalize}"),
                    &read(&values, input.len()),
                    &reference,
                    &bound,
                );
            }
        }
    }
}

#[test]
fn qk_norm_rope_kv_append_is_bit_identical_to_separate_dispatches() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 29;
    let capacity = 8;
    for head_dim in [2, 16, 34, HEAD_DIM, 256] {
        let rope = MetalRopeTable::new(metal.device(), capacity, head_dim, THETA);
        for (q_heads, kv_heads) in [(1, 1), (17, 3)] {
            let kv_dim = kv_heads * head_dim;
            let q_weight = metal.create_buffer(&random_values(head_dim, &mut seed));
            let k_weight = metal.create_buffer(&random_values(head_dim, &mut seed));
            for rows in [1, 3] {
                for start_pos in [0, 3] {
                    for (q_norm, k_norm) in
                        [(false, false), (true, false), (false, true), (true, true)]
                    {
                        let queries = random_values(rows * q_heads * head_dim, &mut seed);
                        let keys = random_values(rows * kv_dim, &mut seed);
                        let values = random_values(keys.len(), &mut seed);
                        let q_ref = metal.create_buffer(&queries);
                        let k_ref = metal.create_buffer(&keys);
                        let q = metal.create_buffer(&queries);
                        let k = metal.create_buffer(&keys);
                        let v = metal.create_buffer(&values);
                        let reference = MetalLayerCache::new(metal.device(), capacity, kv_dim);
                        let cache = MetalLayerCache::new(metal.device(), capacity, kv_dim);
                        let initial_k = random_values(capacity * kv_dim, &mut seed);
                        let initial_v = random_values(capacity * kv_dim, &mut seed);
                        for target in [&reference, &cache] {
                            write(target.keys(), &initial_k);
                            write(target.values(), &initial_v);
                        }
                        let q_norm = q_norm.then_some(q_weight.as_ref());
                        let k_norm = k_norm.then_some(k_weight.as_ref());
                        submit(&metal, |encoder| {
                            kernels.encode_qk_rmsnorm_rope(
                                encoder, &q_ref, q_norm, &rope, rows, q_heads, start_pos, EPS,
                            );
                            kernels.encode_qk_rmsnorm_rope(
                                encoder,
                                &k_ref,
                                k_norm,
                                &rope,
                                rows,
                                kv_heads,
                                start_pos,
                                3.0 * EPS,
                            );
                            kernels
                                .encode_kv_append(encoder, &k_ref, &v, &reference, start_pos, rows);
                        });
                        submit(&metal, |encoder| {
                            kernels.encode_qk_rmsnorm_rope_kv_append(
                                encoder,
                                &q,
                                &k,
                                &v,
                                q_norm,
                                k_norm,
                                &rope,
                                &cache,
                                rows,
                                q_heads,
                                start_pos,
                                EPS,
                                3.0 * EPS,
                            );
                        });
                        let name = format!(
                            "Q/K RoPE KV head_dim={head_dim} heads={q_heads}/{kv_heads} rows={rows} start={start_pos}"
                        );
                        assert_bits(
                            &name,
                            &read(&q, queries.len()),
                            &read(&q_ref, queries.len()),
                        );
                        assert_bits(&name, &read(&k, keys.len()), &read(&k_ref, keys.len()));
                        assert_bits("Q/K RoPE V input", &read(&v, values.len()), &values);
                        assert_bits(
                            &name,
                            &read(cache.keys(), initial_k.len()),
                            &read(reference.keys(), initial_k.len()),
                        );
                        assert_bits(
                            &name,
                            &read(cache.values(), initial_v.len()),
                            &read(reference.values(), initial_v.len()),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn kv_append_matches_cpu_and_keeps_fixed_capacity() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 37;
    let capacity = 7;
    let cache = MetalLayerCache::new(metal.device(), capacity, KV_DIM);
    let mut cpu = LayerCache::new(KV_DIM);
    write(cache.keys(), &vec![0.125; capacity * KV_DIM]);
    write(cache.values(), &vec![-0.5; capacity * KV_DIM]);
    for (start_pos, rows) in [(0, 2), (2, 1), (3, 4)] {
        let keys = random_values(rows * KV_DIM, &mut seed);
        let values = random_values(rows * KV_DIM, &mut seed);
        let k = metal.create_buffer(&keys);
        let v = metal.create_buffer(&values);
        cpu.append(&keys, &values, rows);
        submit(&metal, |encoder| {
            kernels.encode_kv_append(encoder, &k, &v, &cache, start_pos, rows)
        });
        let actual_k = read(cache.keys(), capacity * KV_DIM);
        let actual_v = read(cache.values(), capacity * KV_DIM);
        assert_bits("kv_append keys", &actual_k[..cpu.keys().len()], cpu.keys());
        assert_bits(
            "kv_append values",
            &actual_v[..cpu.values().len()],
            cpu.values(),
        );
        assert!(actual_k[cpu.keys().len()..].iter().all(|x| *x == 0.125));
        assert!(actual_v[cpu.values().len()..].iter().all(|x| *x == -0.5));
        assert_eq!(cache.capacity(), capacity);
        assert_eq!(cache.kv_dim(), KV_DIM);
        assert_eq!(
            cache.keys().length(),
            (capacity * KV_DIM * mem::size_of::<f32>()) as u64
        );
        assert_eq!(cache.values().length(), cache.keys().length());
    }
}

#[test]
fn attention_within_f32_error_bound_for_gqa_and_causal_mask() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 41;
    let mut cases = vec![(0, 33)];
    for attended_len in [1, 2, 31, 33, 128, 300] {
        cases.push((attended_len - 1, 1));
        let rows = attended_len.min(3);
        if rows > 1 {
            cases.push((attended_len - rows, rows));
        }
    }
    for (start_pos, rows) in cases {
        let cached_len = start_pos + rows;
        for mode in ["random", "uniform", "wide"] {
            let mut queries = random_values(rows * Q_DIM, &mut seed);
            let mut keys = random_values(cached_len * KV_DIM, &mut seed);
            let mut values = random_values(keys.len(), &mut seed);
            if mode == "uniform" {
                queries.fill(0.0);
            } else if mode == "wide" {
                // Ascending scores repeatedly rescale each group's running maximum;
                // the other Q head sharing its K/V sees the reversed score order.
                for pos in 0..rows {
                    for q_head in 0..Q_HEADS {
                        let q_start = pos * Q_DIM + q_head * HEAD_DIM;
                        queries[q_start..q_start + HEAD_DIM].fill(if q_head % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        });
                    }
                }
                for key_pos in 0..cached_len {
                    let score = if cached_len == 1 {
                        0.0
                    } else {
                        -30.0 + 60.0 * key_pos as f32 / (cached_len - 1) as f32
                    };
                    for kv_head in 0..KV_HEADS {
                        let k_start = key_pos * KV_DIM + kv_head * HEAD_DIM;
                        let value = score * (HEAD_DIM as f32).sqrt() / HEAD_DIM as f32;
                        keys[k_start..k_start + HEAD_DIM].fill(value);
                    }
                }
            }
            for key in values.as_chunks_mut::<HEAD_DIM>().0 {
                key[0] = 0.0;
            }
            let (reference, bound) = attention_f64(&queries, &keys, &values, rows, start_pos);
            let capacity = cached_len + 7;
            let cache = MetalLayerCache::new(metal.device(), capacity, KV_DIM);
            // Poison unused capacity so reading beyond the initialized prefix fails.
            write(cache.keys(), &vec![f32::NAN; capacity * KV_DIM]);
            write(cache.values(), &vec![f32::NAN; capacity * KV_DIM]);
            write(cache.keys(), &keys);
            write(cache.values(), &values);
            let q = metal.create_buffer(&queries);
            let output = metal.create_buffer(&vec![0.125; rows * Q_DIM + 7]);
            submit(&metal, |encoder| {
                kernels.encode_attention(
                    encoder, &q, &cache, &output, rows, start_pos, Q_HEADS, HEAD_DIM,
                )
            });
            let actual = read(&output, rows * Q_DIM + 7);
            assert_within_bound(
                &format!("attention start={start_pos} rows={rows} mode={mode}"),
                &actual[..reference.len()],
                &reference,
                &bound,
            );
            assert_bits(
                "attention output tail",
                &actual[reference.len()..],
                &[0.125; 7],
            );
            assert_bits("attention Q input", &read(&q, queries.len()), &queries);
            assert_bits("attention K cache", &read(cache.keys(), keys.len()), &keys);
            assert_bits(
                "attention V cache",
                &read(cache.values(), values.len()),
                &values,
            );
        }
    }
}

#[test]
fn silu_mul_matches_cpu_expression() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 71;
    let mut gates = random_values(257, &mut seed);
    gates[..6].copy_from_slice(&[-20.0, -1.0, -0.0, 0.0, 1.0, 20.0]);
    let ups = random_values(gates.len(), &mut seed);
    let expected: Vec<_> = gates
        .iter()
        .zip(&ups)
        .map(|(&g, u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let gate = metal.create_buffer(&gates);
    let up = metal.create_buffer(&ups);
    submit(&metal, |encoder| {
        kernels.encode_silu_mul(encoder, &gate, &up, gates.len())
    });
    assert_close("silu_mul", &read(&gate, gates.len()), &expected, 2e-6);
}

#[test]
fn gate_up_silu_q8_is_bit_identical_to_separate_dispatches() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 79;
    for in_features in [32, 64, 96, 256, 288, 2048] {
        for out_features in [1, 17, 2049] {
            let input = random_values(in_features, &mut seed);
            let gate_weights =
                Weights::quantize_int8(&random_values(out_features * in_features, &mut seed), 32)
                    .to_metal(&metal, in_features);
            let up_weights =
                Weights::quantize_int8(&random_values(out_features * in_features, &mut seed), 32)
                    .to_metal(&metal, in_features);
            let x = metal.create_buffer(&input);
            let gate_ref = metal.create_scratch_buffer(out_features);
            let up_ref = metal.create_scratch_buffer(out_features);
            let gate = metal.create_buffer(&vec![0.125; out_features + 7]);
            let up = metal.create_buffer(&vec![-0.5; out_features + 7]);
            submit(&metal, |encoder| {
                metal.encode_matmul(
                    encoder,
                    &x,
                    &gate_weights,
                    &gate_ref,
                    1,
                    out_features,
                    in_features,
                );
                metal.encode_matmul(
                    encoder,
                    &x,
                    &up_weights,
                    &up_ref,
                    1,
                    out_features,
                    in_features,
                );
                kernels.encode_silu_mul(encoder, &gate_ref, &up_ref, out_features);
            });
            submit(&metal, |encoder| {
                assert!(metal.encode_gate_up_silu_q8(
                    encoder,
                    &x,
                    &gate_weights,
                    &up_weights,
                    &gate,
                    &up,
                    out_features,
                    in_features,
                ));
            });
            let name = format!("gate/up SiLU Q8 in={in_features} out={out_features}");
            let actual_gate = read(&gate, out_features + 7);
            let actual_up = read(&up, out_features + 7);
            assert_bits(
                &name,
                &actual_gate[..out_features],
                &read(&gate_ref, out_features),
            );
            assert_bits(
                &name,
                &actual_up[..out_features],
                &read(&up_ref, out_features),
            );
            assert_bits("SiLU gate tail", &actual_gate[out_features..], &[0.125; 7]);
            assert_bits("SiLU up tail", &actual_up[out_features..], &[-0.5; 7]);
            assert_bits("SiLU projection input", &read(&x, input.len()), &input);
        }
    }
}

#[test]
fn residual_add_is_bit_identical_to_cpu() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 83;
    let input = random_values(257, &mut seed);
    let residual = random_values(input.len(), &mut seed);
    let expected: Vec<_> = residual.iter().zip(&input).map(|(r, x)| r + x).collect();
    let values = metal.create_buffer(&input);
    let r = metal.create_buffer(&residual);
    submit(&metal, |encoder| {
        kernels.encode_residual_add(encoder, &values, &r, input.len())
    });
    assert_bits("residual_add", &read(&values, input.len()), &expected);
}

#[test]
fn residual_rmsnorm_is_bit_identical_to_separate_dispatches() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 89;
    for width in [1, 17, HEAD_DIM, 255, 256, 257, 2049, 4096] {
        for rows in [1, 3] {
            let input = random_values(rows * width, &mut seed);
            let residual = random_values(input.len(), &mut seed);
            let weights = random_values(width, &mut seed);
            let reference = metal.create_buffer(&input);
            let values = metal.create_buffer(&input);
            let r = metal.create_buffer(&residual);
            let weight = metal.create_buffer(&weights);
            let output = metal.create_buffer(&vec![0.125; input.len() + 7]);
            submit(&metal, |encoder| {
                kernels.encode_residual_add(encoder, &reference, &r, input.len());
            });
            let summed = read(&reference, input.len());
            submit(&metal, |encoder| {
                kernels.encode_rmsnorm(encoder, &reference, &weight, rows, width, EPS);
            });
            submit(&metal, |encoder| {
                kernels.encode_residual_rmsnorm(
                    encoder, &values, &r, &weight, &output, rows, width, EPS,
                );
            });
            let name = format!("residual RMSNorm width={width} rows={rows}");
            assert_bits(&name, &read(&values, input.len()), &summed);
            let actual = read(&output, input.len() + 7);
            assert_bits(
                &name,
                &actual[..input.len()],
                &read(&reference, input.len()),
            );
            assert_bits("RMSNorm output tail", &actual[input.len()..], &[0.125; 7]);
            assert_bits("RMSNorm residual input", &read(&r, input.len()), &residual);
        }
    }
}

#[test]
fn attention_chain_matches_attention_forward() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 97;
    let hidden_dim = 64;
    let capacity = 7;
    let rope = MetalRopeTable::new(metal.device(), capacity, HEAD_DIM, THETA);
    for normalize in [true, false] {
        let mut weight = |count| {
            random_values(count, &mut seed)
                .iter()
                .map(|x| x * 0.125)
                .collect::<Vec<_>>()
        };
        let wq = weight(Q_DIM * hidden_dim);
        let wk = weight(KV_DIM * hidden_dim);
        let wv = weight(KV_DIM * hidden_dim);
        let wo: Vec<_> = weight(hidden_dim * Q_DIM)
            .iter()
            .map(|x| x * 0.125)
            .collect();
        let q_norm: Vec<_> = random_values(HEAD_DIM, &mut seed)
            .iter()
            .map(|x| x + 1.5)
            .collect();
        let k_norm: Vec<_> = random_values(HEAD_DIM, &mut seed)
            .iter()
            .map(|x| x + 1.5)
            .collect();
        let wq_gpu = Weights::MetalF32 {
            buffer: metal.create_buffer(&wq),
            len: wq.len(),
        };
        let wk_gpu = Weights::MetalF32 {
            buffer: metal.create_buffer(&wk),
            len: wk.len(),
        };
        let wv_gpu = Weights::MetalF32 {
            buffer: metal.create_buffer(&wv),
            len: wv.len(),
        };
        let wo_gpu = Weights::MetalF32 {
            buffer: metal.create_buffer(&wo),
            len: wo.len(),
        };
        let q_weight = metal.create_buffer(&q_norm);
        let k_weight = metal.create_buffer(&k_norm);
        let attention = Attention::new(
            wq.into(),
            wk.into(),
            wv.into(),
            wo.into(),
            normalize.then(|| RmsNorm::new(q_norm, EPS)),
            normalize.then(|| RmsNorm::new(k_norm, EPS)),
            hidden_dim,
            Q_HEADS,
            KV_HEADS,
            HEAD_DIM,
            THETA,
        );
        let cache = MetalLayerCache::new(metal.device(), capacity, KV_DIM);
        let mut cpu_cache = LayerCache::new(KV_DIM);
        // Prefill, decode at nonzero start, a second chunk, and the last capacity position.
        for (start_pos, rows) in [(0, 3), (3, 1), (4, 2), (6, 1)] {
            let input = random_values(rows * hidden_dim, &mut seed);
            let expected = attention.forward(&input, rows, start_pos, &mut cpu_cache);
            let x = metal.create_buffer(&input);
            let q = metal.create_scratch_buffer(rows * Q_DIM);
            let k = metal.create_scratch_buffer(rows * KV_DIM);
            let v = metal.create_scratch_buffer(rows * KV_DIM);
            let heads = metal.create_scratch_buffer(rows * Q_DIM);
            let output = metal.create_scratch_buffer(rows * hidden_dim);
            // Four matmuls and fused attention, one encoder and one commit.
            submit(&metal, |encoder| {
                metal.encode_matmul(encoder, &x, &wq_gpu, &q, rows, Q_DIM, hidden_dim);
                metal.encode_matmul(encoder, &x, &wk_gpu, &k, rows, KV_DIM, hidden_dim);
                metal.encode_matmul(encoder, &x, &wv_gpu, &v, rows, KV_DIM, hidden_dim);
                kernels.encode_qk_rmsnorm_rope(
                    encoder,
                    &q,
                    if normalize { Some(&q_weight) } else { None },
                    &rope,
                    rows,
                    Q_HEADS,
                    start_pos,
                    EPS,
                );
                kernels.encode_qk_rmsnorm_rope(
                    encoder,
                    &k,
                    if normalize { Some(&k_weight) } else { None },
                    &rope,
                    rows,
                    KV_HEADS,
                    start_pos,
                    EPS,
                );
                kernels.encode_kv_append(encoder, &k, &v, &cache, start_pos, rows);
                kernels.encode_attention(
                    encoder, &q, &cache, &heads, rows, start_pos, Q_HEADS, HEAD_DIM,
                );
                metal.encode_matmul(encoder, &heads, &wo_gpu, &output, rows, hidden_dim, Q_DIM);
            });
            assert_close(
                &format!("Attention::forward start={start_pos} norm={normalize}"),
                &read(&output, expected.len()),
                &expected,
                2e-5,
            );
            assert_close(
                "attention K cache",
                &read(cache.keys(), cpu_cache.keys().len()),
                cpu_cache.keys(),
                1e-5,
            );
            assert_close(
                "attention V cache",
                &read(cache.values(), cpu_cache.values().len()),
                cpu_cache.values(),
                3e-6,
            );
        }
    }
}

#[test]
fn encode_matmul_variants_are_bit_identical_to_synchronous() {
    let Some((metal, _)) = context() else { return };
    let mut seed = 101;
    let rows = 3;
    let out_features = 19;
    for in_features in [17, 64, 5504] {
        let input = random_values(rows * in_features, &mut seed);
        let weights = random_values(out_features * in_features, &mut seed);
        let x = metal.create_buffer(&input);
        // Exercise reuse of a larger activation allocation as well.
        let output = metal.create_scratch_buffer(rows * out_features + 7);
        let w = metal.create_buffer(&weights);
        let expected = metal.matmul_with_buffer(&input, &w, out_features, in_features);
        let w = Weights::MetalF32 {
            buffer: w,
            len: weights.len(),
        };
        submit(&metal, |encoder| {
            metal.encode_matmul(encoder, &x, &w, &output, rows, out_features, in_features)
        });
        assert_bits(
            &format!("encode f32 in={in_features}"),
            &read(&output, expected.len()),
            &expected,
        );
        let bf16: Vec<_> = weights
            .iter()
            .map(|x| half::bf16::from_f32(*x).to_bits())
            .collect();
        let w = metal.create_buffer_raw(bf16.as_ptr().cast(), mem::size_of_val(bf16.as_slice()));
        let expected = metal.matmul_bf16_with_buffer(&input, &w, out_features, in_features);
        let w = Weights::MetalBf16 {
            buffer: w,
            len: bf16.len(),
        };
        submit(&metal, |encoder| {
            metal.encode_matmul(encoder, &x, &w, &output, rows, out_features, in_features)
        });
        assert_bits(
            &format!("encode bf16 in={in_features}"),
            &read(&output, expected.len()),
            &expected,
        );
    }
    for (in_features, block_size) in [(64, 32), (73, 73), (16, 16)] {
        let input = random_values(rows * in_features, &mut seed);
        let weights = random_values(out_features * in_features, &mut seed);
        let Weights::Int8 { data, scales, .. } = Weights::quantize_int8(&weights, block_size)
        else {
            unreachable!()
        };
        let w = metal.create_buffer_raw(data.as_ptr().cast(), data.len());
        let scales = metal.create_buffer(&scales);
        let x = metal.create_buffer(&input);
        let output = metal.create_scratch_buffer(rows * out_features);
        let expected =
            metal.matmul_q8_with_buffer(&input, &w, &scales, block_size, out_features, in_features);
        let w = Weights::MetalInt8 {
            data: w,
            scales,
            block_size,
            len: weights.len(),
        };
        submit(&metal, |encoder| {
            metal.encode_matmul(encoder, &x, &w, &output, rows, out_features, in_features)
        });
        assert_bits(
            &format!("encode q8 in={in_features} block={block_size}"),
            &read(&output, expected.len()),
            &expected,
        );
    }
}

#[test]
fn qkv_q8_is_bit_identical_to_separate_dispatches() {
    let Some((metal, _)) = context() else {
        return;
    };
    let mut seed = 107;
    for in_features in [32, 64, 96, 288, 2048] {
        for (q_dim, kv_dim) in [(1, 1), (17, 3), (257, 17), (2049, 17)] {
            let input = random_values(in_features, &mut seed);
            let widths = [q_dim, kv_dim, kv_dim];
            let weights = widths.map(|width| {
                Weights::quantize_int8(&random_values(width * in_features, &mut seed), 32)
                    .to_metal(&metal, in_features)
            });
            let reference = widths.map(|width| metal.create_buffer(&vec![0.125; width + 7]));
            let output = widths.map(|width| metal.create_buffer(&vec![0.125; width + 7]));
            let x = metal.create_buffer(&input);
            submit(&metal, |encoder| {
                for ((weight, output), width) in weights.iter().zip(&reference).zip(widths) {
                    metal.encode_matmul(encoder, &x, weight, output, 1, width, in_features);
                }
            });
            submit(&metal, |encoder| {
                assert!(metal.encode_qkv_q8(
                    encoder,
                    &x,
                    [&weights[0], &weights[1], &weights[2]],
                    [output[0].as_ref(), output[1].as_ref(), output[2].as_ref()],
                    q_dim,
                    kv_dim,
                    in_features,
                ));
            });
            for (index, ((actual, expected), width)) in
                output.iter().zip(&reference).zip(widths).enumerate()
            {
                assert_bits(
                    &format!("QKV Q8 in={in_features} q={q_dim} kv={kv_dim} projection={index}"),
                    &read(actual, width + 7),
                    &read(expected, width + 7),
                );
            }
            assert_bits("QKV projection input", &read(&x, input.len()), &input);
        }
    }
}

#[test]
fn one_encoder_chain_equals_step_by_step_synchronous() {
    let Some((metal, kernels)) = context() else {
        return;
    };
    let mut seed = 113;
    let rows = 3;
    let hidden_dim = 64;
    let intermediate = 96;
    let input = random_values(rows * hidden_dim, &mut seed);
    let norm_weights: Vec<_> = random_values(hidden_dim, &mut seed)
        .iter()
        .map(|x| x + 1.5)
        .collect();
    let gate_weights: Vec<_> = random_values(intermediate * hidden_dim, &mut seed)
        .iter()
        .map(|x| x * 0.125)
        .collect();
    let up_weights: Vec<_> = random_values(intermediate * hidden_dim, &mut seed)
        .iter()
        .map(|x| half::bf16::from_f32(x * 0.125).to_bits())
        .collect();
    let down_weights: Vec<_> = random_values(hidden_dim * intermediate, &mut seed)
        .iter()
        .map(|x| x * 0.125)
        .collect();
    let down_quantized = Weights::quantize_int8(&down_weights, 32);
    let Weights::Int8 {
        data,
        scales,
        block_size,
        ..
    } = &down_quantized
    else {
        unreachable!()
    };
    let norm_weight = metal.create_buffer(&norm_weights);
    let gate_weight = metal.create_buffer(&gate_weights);
    let up_weight = metal.create_buffer_raw(
        up_weights.as_ptr().cast(),
        mem::size_of_val(up_weights.as_slice()),
    );
    let down_weight = metal.create_buffer_raw(data.as_ptr().cast(), data.len());
    let down_scales = metal.create_buffer(scales);
    let residual = metal.create_buffer(&input);

    // Reference: synchronous matmul APIs and one submission per standalone kernel.
    let norm_sync = metal.create_buffer(&input);
    submit(&metal, |encoder| {
        kernels.encode_rmsnorm(encoder, &norm_sync, &norm_weight, rows, hidden_dim, EPS)
    });
    let normalized = read(&norm_sync, input.len());
    let gate_sync = metal.matmul_with_buffer(&normalized, &gate_weight, intermediate, hidden_dim);
    let up_sync = metal.matmul_bf16_with_buffer(&normalized, &up_weight, intermediate, hidden_dim);
    let gate_sync = metal.create_buffer(&gate_sync);
    let up_sync_buffer = metal.create_buffer(&up_sync);
    submit(&metal, |encoder| {
        kernels.encode_silu_mul(encoder, &gate_sync, &up_sync_buffer, rows * intermediate)
    });
    let activated = read(&gate_sync, rows * intermediate);
    let down_sync = metal.matmul_q8_with_buffer(
        &activated,
        &down_weight,
        &down_scales,
        *block_size,
        hidden_dim,
        intermediate,
    );
    let output_sync = metal.create_buffer(&down_sync);
    submit(&metal, |encoder| {
        kernels.encode_residual_add(encoder, &output_sync, &residual, input.len())
    });
    let expected = read(&output_sync, input.len());

    let norm = metal.create_buffer(&input);
    let gate = metal.create_scratch_buffer(rows * intermediate);
    let up = metal.create_scratch_buffer(rows * intermediate);
    let output = metal.create_scratch_buffer(input.len());
    let gate_weight = Weights::MetalF32 {
        buffer: gate_weight,
        len: gate_weights.len(),
    };
    let up_weight = Weights::MetalBf16 {
        buffer: up_weight,
        len: up_weights.len(),
    };
    let down_weight = Weights::MetalInt8 {
        data: down_weight,
        scales: down_scales,
        block_size: *block_size,
        len: down_weights.len(),
    };
    submit(&metal, |encoder| {
        kernels.encode_rmsnorm(encoder, &norm, &norm_weight, rows, hidden_dim, EPS);
        metal.encode_matmul(
            encoder,
            &norm,
            &gate_weight,
            &gate,
            rows,
            intermediate,
            hidden_dim,
        );
        metal.encode_matmul(
            encoder,
            &norm,
            &up_weight,
            &up,
            rows,
            intermediate,
            hidden_dim,
        );
        kernels.encode_silu_mul(encoder, &gate, &up, rows * intermediate);
        metal.encode_matmul(
            encoder,
            &gate,
            &down_weight,
            &output,
            rows,
            hidden_dim,
            intermediate,
        );
        kernels.encode_residual_add(encoder, &output, &residual, input.len());
    });
    assert_bits("one encoder norm", &read(&norm, input.len()), &normalized);
    assert_bits(
        "one encoder up projection",
        &read(&up, up_sync.len()),
        &up_sync,
    );
    assert_bits(
        "one encoder SiLU gate",
        &read(&gate, activated.len()),
        &activated,
    );
    assert_bits(
        "one encoder final output",
        &read(&output, expected.len()),
        &expected,
    );

    // Check the same mixed-format FFN against the real CPU implementation too.
    let ffn = Ffn::new(
        gate_weights.into(),
        Weights::Bf16(up_weights),
        down_quantized,
        hidden_dim,
        intermediate,
    );
    let cpu_norm = RmsNorm::new(norm_weights, EPS);
    let mut cpu_input = input.clone();
    for row in cpu_input.chunks_exact_mut(hidden_dim) {
        cpu_norm.forward(row);
    }
    let cpu_output: Vec<_> = input
        .iter()
        .zip(ffn.forward(&cpu_input))
        .map(|(residual, ffn)| residual + ffn)
        .collect();
    assert_close(
        "FFN chain vs CPU",
        &read(&output, expected.len()),
        &cpu_output,
        1e-5,
    );
}
