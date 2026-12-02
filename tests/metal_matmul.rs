#![cfg(target_os = "macos")]

use pyxis::matmul::matmul;
use pyxis::metal_matmul::MetalMatmul;
use pyxis::weights::Weights;

fn metal_matmul_or_skip() -> Option<MetalMatmul> {
    let metal = MetalMatmul::new();
    if metal.is_none() {
        eprintln!("Metal not available, skipping test");
    }
    metal
}

fn assert_vec_close(actual: &[f32], expected: &[f32]) {
    assert_vec_close_with_tolerance(actual, expected, 1e-4);
}

fn assert_vec_close_with_tolerance(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());

    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (*actual - *expected).abs() < tolerance,
            "expected {actual} to be close to {expected}"
        );
    }
}

fn f32_to_bf16(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn cpu_matmul_f32(
    input: &[f32],
    weight: &[f32],
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    assert_eq!(input.len(), in_features);
    assert_eq!(weight.len(), out_features * in_features);

    (0..out_features)
        .map(|row| {
            let row_start = row * in_features;
            input
                .iter()
                .zip(&weight[row_start..row_start + in_features])
                .map(|(input, weight)| *input * *weight)
                .sum()
        })
        .collect()
}

fn metal_q8_matmul(
    metal: &MetalMatmul,
    input: &[f32],
    weights: &Weights,
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let metal_weights = weights.to_metal(metal, in_features);
    let Weights::MetalInt8 {
        data,
        scales,
        block_size,
        ..
    } = metal_weights
    else {
        panic!("expected MetalInt8 weights");
    };

    metal.matmul_q8_with_buffer(input, &data, &scales, block_size, out_features, in_features)
}

fn per_row_reference(
    input: &[f32],
    in_features: usize,
    f: impl Fn(&[f32]) -> Vec<f32>,
) -> Vec<f32> {
    input.chunks_exact(in_features).flat_map(f).collect()
}

#[test]
fn metal_matmul_identity() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let input = vec![1.0, 2.0, 3.0];
    let weight = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    let output = metal.matmul(&input, &weight, 3, 3);

    assert_vec_close(&output, &input);
}

#[test]
fn metal_matmul_known_values() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let input = vec![1.0, 2.0, 3.0];
    let weight = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

    let output = metal.matmul(&input, &weight, 2, 3);

    assert_vec_close(&output, &[1.0, 2.0]);
}

#[test]
fn metal_matmul_large() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let input = vec![1.0; 100];
    let weight = vec![1.0; 1000 * 100];

    let output = metal.matmul(&input, &weight, 1000, 100);

    assert_eq!(output.len(), 1000);
    assert!(output.iter().all(|value| *value == 100.0));
}

#[test]
fn metal_matmul_matches_cpu() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 17;
    let input: Vec<f32> = (0..in_features)
        .map(|index| (index as f32 % 7.0) - 3.0)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 17 + 11) % 23) as f32 / 7.0 - 1.5)
        .collect();

    let actual = metal.matmul(&input, &weight, out_features, in_features);
    let expected = matmul(&input, &Weights::F32(weight), out_features, in_features);

    assert_vec_close(&actual, &expected);
}

#[test]
fn metal_matmul_batched_f32_matches_per_row() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 17;
    let input: Vec<f32> = (0..3 * in_features)
        .map(|index| (index as f32 % 7.0) - 3.0)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 17 + 11) % 23) as f32 / 7.0 - 1.5)
        .collect();

    let actual = metal.matmul(&input, &weight, out_features, in_features);
    let expected = per_row_reference(&input, in_features, |row| {
        metal.matmul(row, &weight, out_features, in_features)
    });

    assert_vec_close(&actual, &expected);
}

#[test]
fn metal_matmul_bf16_matches_cpu() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 17;
    let input: Vec<f32> = (0..in_features)
        .map(|index| (index as f32 % 7.0) - 3.0)
        .collect();
    let weight_bf16: Vec<u16> = (0..out_features * in_features)
        .map(|index| ((index * 17 + 11) % 23) as f32 / 7.0 - 1.5)
        .map(f32_to_bf16)
        .collect();
    let weight_buffer = metal.create_buffer_raw(
        weight_bf16.as_ptr() as *const std::ffi::c_void,
        std::mem::size_of_val(weight_bf16.as_slice()),
    );

    let actual = metal.matmul_bf16_with_buffer(&input, &weight_buffer, out_features, in_features);
    let expected = matmul(
        &input,
        &Weights::Bf16(weight_bf16),
        out_features,
        in_features,
    );

    assert_vec_close(&actual, &expected);
}

#[test]
fn metal_matmul_batched_bf16_matches_per_row() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 17;
    let input: Vec<f32> = (0..3 * in_features)
        .map(|index| (index as f32 % 7.0) - 3.0)
        .collect();
    let weight_bf16: Vec<u16> = (0..out_features * in_features)
        .map(|index| ((index * 17 + 11) % 23) as f32 / 7.0 - 1.5)
        .map(f32_to_bf16)
        .collect();
    let weight_buffer = metal.create_buffer_raw(
        weight_bf16.as_ptr() as *const std::ffi::c_void,
        std::mem::size_of_val(weight_bf16.as_slice()),
    );

    let actual = metal.matmul_bf16_with_buffer(&input, &weight_buffer, out_features, in_features);
    let expected = per_row_reference(&input, in_features, |row| {
        metal.matmul_bf16_with_buffer(row, &weight_buffer, out_features, in_features)
    });

    assert_vec_close(&actual, &expected);
}

#[test]
fn metal_matmul_q8_matches_cpu() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 64;
    let input: Vec<f32> = (0..in_features)
        .map(|index| (index as f32 % 7.0) - 3.0)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 17 + 11) % 23) as f32 / 7.0 - 1.5)
        .collect();
    let int8_weights = Weights::quantize_int8(&weight, 32);

    let actual = metal_q8_matmul(&metal, &input, &int8_weights, out_features, in_features);
    let expected = matmul(&input, &int8_weights, out_features, in_features);

    assert_vec_close_with_tolerance(&actual, &expected, 1e-2);
}

#[test]
fn metal_matmul_batched_q8_matches_per_row() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 64;
    let input: Vec<f32> = (0..3 * in_features)
        .map(|index| (index as f32 % 7.0) - 3.0)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 17 + 11) % 23) as f32 / 7.0 - 1.5)
        .collect();
    let int8_weights = Weights::quantize_int8(&weight, 32);
    let metal_weights = int8_weights.to_metal(&metal, in_features);
    let Weights::MetalInt8 {
        data,
        scales,
        block_size,
        ..
    } = metal_weights
    else {
        panic!("expected MetalInt8 weights");
    };

    let actual = metal.matmul_q8_with_buffer(
        &input,
        &data,
        &scales,
        block_size,
        out_features,
        in_features,
    );
    let expected = per_row_reference(&input, in_features, |row| {
        metal.matmul_q8_with_buffer(row, &data, &scales, block_size, out_features, in_features)
    });

    assert_vec_close_with_tolerance(&actual, &expected, 1e-2);
}

#[test]
fn metal_matmul_q8_single_block_rows_match_cpu() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 16;
    let input: Vec<f32> = (0..in_features)
        .map(|index| (index as f32 % 9.0) / 3.0 - 1.25)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 23 + 3) % 31) as f32 / 11.0 - 1.4)
        .collect();
    let int8_weights = Weights::quantize_int8(&weight, in_features);

    let actual = metal_q8_matmul(&metal, &input, &int8_weights, out_features, in_features);
    let expected = matmul(&input, &int8_weights, out_features, in_features);

    assert_vec_close_with_tolerance(&actual, &expected, 1e-2);
}

#[test]
fn metal_matmul_batched_q8_single_block_rows_match_per_row() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 16;
    let input: Vec<f32> = (0..3 * in_features)
        .map(|index| (index as f32 % 9.0) / 3.0 - 1.25)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 23 + 3) % 31) as f32 / 11.0 - 1.4)
        .collect();
    let int8_weights = Weights::quantize_int8(&weight, in_features);
    let metal_weights = int8_weights.to_metal(&metal, in_features);
    let Weights::MetalInt8 {
        data,
        scales,
        block_size,
        ..
    } = metal_weights
    else {
        panic!("expected MetalInt8 weights");
    };

    let actual = metal.matmul_q8_with_buffer(
        &input,
        &data,
        &scales,
        block_size,
        out_features,
        in_features,
    );
    let expected = per_row_reference(&input, in_features, |row| {
        metal.matmul_q8_with_buffer(row, &data, &scales, block_size, out_features, in_features)
    });

    assert_vec_close_with_tolerance(&actual, &expected, 1e-2);
}

#[test]
fn metal_matmul_q8_gguf_block_size() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 512;
    let input: Vec<f32> = (0..in_features)
        .map(|index| (index as f32 % 11.0) / 5.0 - 1.0)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 19 + 5) % 29) as f32 / 13.0 - 1.1)
        .collect();
    let int8_weights = Weights::quantize_int8(&weight, 32);

    let actual = metal_q8_matmul(&metal, &input, &int8_weights, out_features, in_features);
    let expected = matmul(&input, &int8_weights, out_features, in_features);

    assert_vec_close_with_tolerance(&actual, &expected, 1e-2);
}

#[test]
fn metal_matmul_matches_cpu_transformer_dimensions() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 2048;
    let in_features = 2048;
    let input: Vec<f32> = (0..in_features)
        .map(|index| (index as f32 % 31.0) / 17.0 - 0.9)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 29 + 7) % 37) as f32 / 19.0 - 0.95)
        .collect();

    let actual = metal.matmul(&input, &weight, out_features, in_features);
    let expected = cpu_matmul_f32(&input, &weight, out_features, in_features);

    assert_vec_close_with_tolerance(&actual, &expected, 1e-2);
}

#[test]
fn metal_matmul_multi_tile() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 64;
    let in_features = 5504;
    let input: Vec<f32> = (0..in_features)
        .map(|index| (index as f32 % 43.0) / 23.0 - 0.85)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 31 + 13) % 47) as f32 / 29.0 - 0.8)
        .collect();

    let actual = metal.matmul(&input, &weight, out_features, in_features);
    let expected = cpu_matmul_f32(&input, &weight, out_features, in_features);

    assert_vec_close_with_tolerance(&actual, &expected, 1e-2);
}

#[test]
fn metal_buffer_matmul_matches_cpu() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let out_features = 16;
    let in_features = 17;
    let input: Vec<f32> = (0..in_features)
        .map(|index| (index as f32 % 7.0) - 3.0)
        .collect();
    let weight: Vec<f32> = (0..out_features * in_features)
        .map(|index| ((index * 17 + 11) % 23) as f32 / 7.0 - 1.5)
        .collect();
    let weight_buffer = metal.create_buffer(&weight);

    let actual_with_buffer =
        metal.matmul_with_buffer(&input, &weight_buffer, out_features, in_features);
    let metal_weights = Weights::MetalF32 {
        buffer: weight_buffer,
        len: weight.len(),
    };
    let actual = matmul(&input, &metal_weights, out_features, in_features);
    let expected = matmul(&input, &Weights::F32(weight), out_features, in_features);

    assert_vec_close(&actual_with_buffer, &expected);
    assert_vec_close(&actual, &expected);
}

#[test]
fn weights_to_metal_f32() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let weights = Weights::F32(vec![1.0, 2.0, 3.0, 4.0]);

    let metal_weights = weights.to_metal(&metal, 4);

    assert_eq!(metal_weights.len(), 4);
    let Weights::MetalF32 { len, .. } = metal_weights else {
        panic!("expected MetalF32 weights");
    };
    assert_eq!(len, 4);
}

#[test]
fn weights_to_metal_bf16() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let weights = Weights::Bf16(vec![f32_to_bf16(1.5), f32_to_bf16(-2.0)]);

    let metal_weights = weights.to_metal(&metal, 2);

    assert_eq!(metal_weights.len(), 2);
    let Weights::MetalBf16 { buffer, len } = metal_weights else {
        panic!("expected MetalBf16 weights");
    };
    assert_eq!(len, 2);
    assert_eq!(buffer.length(), (2 * std::mem::size_of::<u16>()) as u64);
}

#[test]
fn weights_to_metal_bf16_creates_metal_bf16() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let weights = Weights::Bf16(vec![f32_to_bf16(0.5), f32_to_bf16(4.0), f32_to_bf16(-8.0)]);

    let metal_weights = weights.to_metal(&metal, 3);

    let Weights::MetalBf16 { len, .. } = metal_weights else {
        panic!("expected MetalBf16 weights");
    };
    assert_eq!(len, 3);
}

#[test]
fn weights_to_metal_int8_creates_metal_int8() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let weights = Weights::quantize_int8(&[0.5, 4.0, -8.0, 1.25, -3.5], 5);

    let metal_weights = weights.to_metal(&metal, 5);

    assert_eq!(metal_weights.len(), 5);
    let Weights::MetalInt8 {
        data,
        scales,
        block_size,
        len,
    } = metal_weights
    else {
        panic!("expected MetalInt8 weights");
    };
    assert_eq!(len, 5);
    assert_eq!(block_size, 5);
    assert_eq!(data.length(), 5);
    assert_eq!(scales.length(), std::mem::size_of::<f32>() as u64);
}

#[test]
fn weights_to_metal_int8_incompatible_layout_stays_int8() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let weight: Vec<f32> = (0..16).map(|index| index as f32 - 8.0).collect();
    let weights = Weights::quantize_int8(&weight, 4);

    let metal_weights = weights.to_metal(&metal, 16);

    let Weights::Int8 {
        block_size,
        num_elements,
        ..
    } = metal_weights
    else {
        panic!("expected Int8 weights to stay on CPU");
    };
    assert_eq!(block_size, 4);
    assert_eq!(num_elements, 16);
}

/// T1 for the tiled Q8_0 kernel used for several rows (prefill): every output is within the
/// f32 error bound of an f64 reference. Each term q * d * x is formed with up to two roundings
/// and the in_features terms are summed in some order, so
/// |y - y64| <= gamma(in_features + 2) * sum |q * d * x|, gamma(n) = n u / (1 - n u),
/// u = 2^-24, whatever the summation order. Covers partial row and token tiles.
#[test]
fn metal_matmul_q8_many_rows_match_one_row_at_a_time_exactly() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let mut seed = 0x5eed_u64;
    let mut random = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((seed >> 40) as u32) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    };
    // Row counts below, at and above one input-row group; out counts not a multiple of the
    // weight rows per threadgroup.
    for (num_rows, out_features, in_features) in [
        (2, 64, 64),
        (8, 17, 96),
        (15, 100, 2048),
        (17, 2050, 256),
        (33, 72, 6144),
    ] {
        let weight: Vec<f32> = (0..out_features * in_features).map(|_| random()).collect();
        let input: Vec<f32> = (0..num_rows * in_features)
            .map(|_| random() * 4.0)
            .collect();
        let int8_weights = Weights::quantize_int8(&weight, 32);
        let batched = metal_q8_matmul(&metal, &input, &int8_weights, out_features, in_features);
        let one_at_a_time: Vec<f32> = input
            .chunks(in_features)
            .flat_map(|row| metal_q8_matmul(&metal, row, &int8_weights, out_features, in_features))
            .collect();
        assert_eq!(
            batched.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            one_at_a_time
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "rows={num_rows} out={out_features} in={in_features}"
        );
    }
}
