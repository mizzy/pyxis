#![cfg(target_os = "macos")]

use pyxis::matmul::matmul;
use pyxis::metal_matmul::{MetalMatmul, Q8Batched};
use pyxis::weights::Weights;

fn metal_matmul_or_skip() -> Option<MetalMatmul> {
    if metal::Device::system_default().is_none() {
        eprintln!("Metal not available, skipping test");
        return None;
    }
    Some(MetalMatmul::new().expect("Metal matmul shaders must compile on an available device"))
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
    let Some(mut metal) = metal_matmul_or_skip() else {
        return;
    };
    metal.set_q8_batched(Q8Batched::Rows);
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

    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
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
    let Some(mut metal) = metal_matmul_or_skip() else {
        return;
    };
    metal.set_q8_batched(Q8Batched::Rows);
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

    assert_eq!(
        actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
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

/// The rows kernel preserves the mat-vec summation order, including partial tiles.
#[test]
fn metal_matmul_q8_many_rows_match_one_row_at_a_time_exactly() {
    let Some(mut metal) = metal_matmul_or_skip() else {
        return;
    };
    metal.set_q8_batched(Q8Batched::Rows);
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

fn q8_mm_inputs(num_rows: usize, out_features: usize, in_features: usize) -> (Vec<f32>, Weights) {
    let mut seed = 0x5eed_cafe_u64;
    let mut random = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 40) as u32 as f32 / (1u32 << 24) as f32
    };
    let input = (0..num_rows * in_features)
        .map(|_| (random() * 2.0 - 1.0) * 4.0)
        .collect();
    // Use non-power-of-two f32 scales so q * d exercises dequantization rounding.
    let scales = (0..out_features * in_features / 32)
        .map(|_| (0.01 + random()) / 127.0)
        .collect();
    let data = (0..out_features * in_features)
        .map(|_| (random() * 256.0) as i16 as i8)
        .collect();
    (
        input,
        Weights::Int8 {
            data,
            scales,
            block_size: 32,
            num_elements: out_features * in_features,
        },
    )
}

fn assert_q8_mm_forward_error(
    actual: &[f32],
    rows_output: Option<&[f32]>,
    input: &[f32],
    weights: &Weights,
    out_features: usize,
    in_features: usize,
) {
    // Keep this in sync with the fixed MM_NSG in Q8_MM_SOURCE.
    const NSG: usize = 8;
    let Weights::Int8 {
        data,
        scales,
        block_size: 32,
        ..
    } = weights
    else {
        panic!("expected Q8_0 weights");
    };
    let gamma = |n: usize, u: f64| n as f64 * u / (1.0 - n as f64 * u);
    // The eight SIMD groups chain chunks s, s+8, ...; each 64-wide chunk takes 8 MMAs.
    // Bound an MMA's sum of 8 products and the old accumulator by depth 9, even
    // if the implementation serializes every addition. With m = ceil((K/64)/NSG),
    // allow one rounding for q*d, one for its product with x, 9*8*m for the MMA
    // chain, and NSG for the final ascending, sequential reduction from zero.
    // Thus B32 = gamma_(2 + 9*8*m + NSG) * sum |q*d*x|, u = 2^-24.
    // Also bound the f64 reference (product + K additions) with gamma64_(K+1).
    // Inflate the computed absolute sum by 1/(1-gamma64) to cover its rounding.
    // Test values are normal and finite, so the relative rounding model applies.
    let max_chunks = (in_features / 64).div_ceil(NSG);
    let gamma32 = gamma(2 + 9 * 8 * max_chunks + NSG, 2.0_f64.powi(-24));
    let gamma64 = gamma(in_features + 1, 2.0_f64.powi(-53));
    let num_rows = input.len() / in_features;
    assert_eq!(actual.len(), num_rows * out_features);
    if let Some(rows_output) = rows_output {
        assert_eq!(rows_output.len(), actual.len());
    }
    let mut max_ratio = 0.0_f64;
    let mut max_rows_ratio = 0.0_f64;
    for (token, x) in input.chunks_exact(in_features).enumerate() {
        for row in 0..out_features {
            let mut reference = 0.0_f64;
            let mut sum_abs = 0.0_f64;
            for (k, &x) in x.iter().enumerate() {
                // q * d is exact in f64: an i8 times an f32 needs at most 32 bits.
                let weight = f64::from(data[row * in_features + k])
                    * f64::from(scales[row * (in_features / 32) + k / 32]);
                let term = weight * f64::from(x);
                reference += term;
                sum_abs += term.abs();
            }
            let bound = (gamma32 + gamma64) * sum_abs / (1.0 - gamma64);
            let index = token * out_features + row;
            let error = (f64::from(actual[index]) - reference).abs();
            assert!(
                error <= bound,
                "token={token} out_row={row} K={in_features}: actual={} reference={reference} error={error} bound={bound}",
                actual[index]
            );
            max_ratio = max_ratio.max(error / bound);
            if let Some(rows_output) = rows_output {
                let difference = (f64::from(actual[index]) - f64::from(rows_output[index])).abs();
                assert!(
                    difference <= bound,
                    "token={token} out_row={row} K={in_features}: mm/rows difference={difference} bound={bound}"
                );
                max_rows_ratio = max_rows_ratio.max(difference / bound);
            }
        }
    }
    eprintln!(
        "rows={num_rows} out={out_features} in={in_features} NSG={NSG}: max(error/bound)={max_ratio:.6}, max(mm-rows/bound)={max_rows_ratio:.6}"
    );
}

#[test]
fn metal_matmul_q8_mm_lane_layout_matches_store() {
    let Some(metal) = metal_matmul_or_skip() else {
        return;
    };
    let source = r#"
#include <metal_stdlib>
using namespace metal;
kernel void check_lane_layout(device float* output [[buffer(0)]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint fm = ((lane / 4) & 4) + ((lane / 2) % 4);
    uint fn = ((lane / 4) & 2) * 2 + (lane % 2) * 2;
    simdgroup_float8x8 lane_matrix;
    lane_matrix.thread_elements()[0] = float(fm * 8 + fn + 1);
    lane_matrix.thread_elements()[1] = float(fm * 8 + fn + 2);
    simdgroup_store(lane_matrix, output, 8);
}
"#;
    let library = metal
        .device()
        .new_library_with_source(source, &metal::CompileOptions::new())
        .expect("compile lane-layout check");
    let function = library.get_function("check_lane_layout", None).unwrap();
    let pipeline = metal
        .device()
        .new_compute_pipeline_state_with_function(&function)
        .unwrap();
    assert_eq!(pipeline.thread_execution_width(), 32);
    let output = metal.create_buffer(&[f32::NAN; 64]);
    let cb = metal.command_queue().new_command_buffer();
    let encoder = cb.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.set_buffer(0, Some(&output), 0);
    encoder.dispatch_thread_groups(metal::MTLSize::new(1, 1, 1), metal::MTLSize::new(32, 1, 1));
    encoder.end_encoding();
    cb.commit();
    cb.wait_until_completed();
    assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed);
    let actual = unsafe { std::slice::from_raw_parts(output.contents().cast::<f32>(), 64) };
    let expected: Vec<f32> = (1..=64).map(|value| value as f32).collect();
    assert_eq!(
        actual, expected,
        "unsupported SIMD-group matrix lane layout"
    );
}

#[test]
fn metal_matmul_q8_mm_matches_f64_forward_error_bound() {
    let Some(mut metal) = metal_matmul_or_skip() else {
        return;
    };
    // Force Mm even below the automatic crossover so rows=2 tests the matrix kernel.
    metal.set_q8_batched(Q8Batched::Mm);
    for num_rows in [2, 15, 16, 17, 33] {
        for in_features in [2048, 6144] {
            let out_features = 41;
            let (input, weights) = q8_mm_inputs(num_rows, out_features, in_features);
            let actual = metal_q8_matmul(&metal, &input, &weights, out_features, in_features);
            assert_q8_mm_forward_error(&actual, None, &input, &weights, out_features, in_features);
        }
    }
    // Partial fragments, ten chunks split over eight SIMD groups, and idle groups.
    for (num_rows, out_features, in_features) in [(17, 2057, 640), (17, 4097, 256), (2, 17, 64)] {
        let (input, weights) = q8_mm_inputs(num_rows, out_features, in_features);
        let actual = metal_q8_matmul(&metal, &input, &weights, out_features, in_features);
        assert_q8_mm_forward_error(&actual, None, &input, &weights, out_features, in_features);
    }
}

#[test]
fn metal_matmul_q8_mm_and_rows_agree_on_prefill_shapes() {
    let Some(mut metal) = metal_matmul_or_skip() else {
        return;
    };
    for (num_rows, out_features, in_features) in [
        (15, 2048, 2048),
        (15, 6144, 2048),
        (15, 2048, 6144),
        (15, 1024, 2048),
    ] {
        let (input, weights) = q8_mm_inputs(num_rows, out_features, in_features);
        let metal_weights = weights.to_metal(&metal, in_features);
        let input_buffer = metal.create_buffer(&input);
        let output_buffer = metal.create_scratch_buffer(num_rows * out_features);
        let mut outputs = Vec::new();
        for mode in [Q8Batched::Mm, Q8Batched::Rows] {
            metal.set_q8_batched(mode);
            let cb = metal.command_queue().new_command_buffer();
            let encoder = cb.new_compute_command_encoder();
            metal.encode_matmul(
                encoder,
                &input_buffer,
                &metal_weights,
                &output_buffer,
                num_rows,
                out_features,
                in_features,
            );
            encoder.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            assert_eq!(cb.status(), metal::MTLCommandBufferStatus::Completed);
            outputs.push(
                unsafe {
                    std::slice::from_raw_parts(
                        output_buffer.contents().cast::<f32>(),
                        num_rows * out_features,
                    )
                }
                .to_vec(),
            );
        }
        assert_q8_mm_forward_error(
            &outputs[0],
            Some(&outputs[1]),
            &input,
            &weights,
            out_features,
            in_features,
        );
    }
}

#[test]
fn metal_matmul_q8_mm_falls_back_for_other_layouts_and_decode() {
    let Some(mut metal) = metal_matmul_or_skip() else {
        return;
    };
    for (num_rows, out_features, in_features, block_size) in [
        (15, 41, 96, 32),
        (17, 40, 224, 32),
        (15, 41, 32, 32),
        (2, 17, 16, 16),
        (15, 40, 2048, 2048),
        (1, 41, 2048, 32),
    ] {
        let input: Vec<f32> = (0..num_rows * in_features)
            .map(|i| (i % 37) as f32 / 17.0 - 0.8)
            .collect();
        let w: Vec<f32> = (0..out_features * in_features)
            .map(|i| ((i * 7919) % 255) as f32 / 255.0 - 0.5)
            .collect();
        let weights = Weights::quantize_int8(&w, block_size);
        metal.set_q8_batched(Q8Batched::Rows);
        let rows = metal_q8_matmul(&metal, &input, &weights, out_features, in_features);
        metal.set_q8_batched(Q8Batched::Mm);
        let mm = metal_q8_matmul(&metal, &input, &weights, out_features, in_features);
        assert_eq!(
            mm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "rows={num_rows} out={out_features} in={in_features} block={block_size}"
        );
    }
}

#[test]
fn metal_matmul_q8_default_uses_row_threshold() {
    let Some(automatic) = metal_matmul_or_skip() else {
        return;
    };
    let Some(mut forced) = metal_matmul_or_skip() else {
        return;
    };
    for num_rows in [2, 4, 8, 15, 16, 32, 64] {
        let (input, weights) = q8_mm_inputs(num_rows, 40, 2048);
        let actual = metal_q8_matmul(&automatic, &input, &weights, 40, 2048);
        forced.set_q8_batched(if num_rows < 8 {
            Q8Batched::Rows
        } else {
            Q8Batched::Mm
        });
        let expected = metal_q8_matmul(&forced, &input, &weights, 40, 2048);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "rows={num_rows}"
        );
    }
}
