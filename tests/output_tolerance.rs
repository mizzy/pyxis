#![cfg(target_os = "macos")]

//! Metal vs the CPU reference under the tolerance standard (plan-speed2.md section 4).
//!
//! T2: the Metal path is fed the CPU reference's greedy tokens (teacher forcing), so a
//!     divergence cannot cascade, and every logit must stay within `NOISE_ENVELOPE` of the
//!     reference.
//! T3: free-running Metal greedy decoding may diverge from the reference only at a near-tie,
//!     a position whose reference top1 − top2 margin is at most 2 × `NOISE_ENVELOPE`.
//!
//! Run: `cargo test --release --test output_tolerance -- --ignored --nocapture`

mod common;

use common::{GGUF_PATH, LogitStats, PROMPTS, margin, tolerance_tokens};
use pyxis::model::Model;
use std::path::Path;

/// The fp-noise envelope D: max |Δlogit| of the CPU reference under ±1-ulp noise on every
/// op output (8 seeds, the 6 prompts x 128 positions of `common`). Measured once, on the
/// commit that added this test, whose arithmetic is main@660b869's, with
/// `cargo test --release --test fp_noise_envelope -- --ignored --nocapture`.
/// Per prompt, max |Δlogit| was chat-math 7.248e-5, code 1.006e-4, japanese 8.202e-5,
/// prose 3.672e-5, list 4.067e-4, passage 6.676e-5. Never re-tuned: a change that exceeds it
/// is reported, not accommodated.
const NOISE_ENVELOPE: f32 = 4.067421e-4;

#[test]
#[ignore = "slow (CPU reference over 6 prompts x 128 tokens): run with --ignored --nocapture"]
fn metal_logits_stay_within_noise_envelope_of_cpu_reference() {
    let path = Path::new(GGUF_PATH);
    assert!(path.exists(), "{GGUF_PATH} not found");
    assert!(
        pyxis::matmul::get_metal_ref().is_some(),
        "Metal is unavailable"
    );
    let cpu = Model::load(path, None, false).expect("load CPU model");
    let metal = Model::load(path, None, true).expect("load Metal model");

    let num_tokens = tolerance_tokens();
    let mut total = LogitStats::default();
    let mut per_prompt = Vec::new();
    let mut divergences = Vec::new();
    println!("{num_tokens} tokens per prompt\n{}", LogitStats::HEADER);
    for (name, prompt) in PROMPTS {
        let (tokens, reference) = cpu.greedy_with_logits(prompt, num_tokens);
        let forced = metal.teacher_forced_logits(prompt, &tokens);
        let mut stats = LogitStats::default();
        for (r, a) in reference.iter().zip(&forced) {
            stats.add(r, a);
        }
        println!("{}", stats.row(name));
        total.merge(&stats);
        per_prompt.push((*name, stats));

        let (free, _) = metal.greedy_with_logits(prompt, num_tokens);
        eprintln!("reference ids {name}: {tokens:?}");
        eprintln!("metal ids {name}: {free:?}");
        let first = tokens.iter().zip(&free).position(|(r, m)| r != m);
        divergences.push((*name, first, first.map(|i| margin(&reference[i]))));
    }
    println!("{}", total.row("all"));

    println!(
        "\n|Δlogit| distribution (histogram bin upper edges)\n{}",
        LogitStats::QUANTILE_HEADER
    );
    for (name, stats) in &per_prompt {
        println!("{}", stats.quantile_row(name));
    }
    println!("{}", total.quantile_row("all"));

    println!(
        "\n| prompt | first divergence in 32 | first divergence in 128 | first divergence in {num_tokens} | reference margin there |"
    );
    println!("|---|---|---|---|---|");
    for (name, first, margin) in &divergences {
        let within = |n: usize| {
            first
                .filter(|&i| i < n)
                .map_or("none".to_string(), |i| i.to_string())
        };
        let margin = margin.map_or("-".to_string(), |m| format!("{m:.3e}"));
        println!(
            "| {name} | {} | {} | {} | {margin} |",
            within(32),
            within(128),
            within(num_tokens)
        );
    }
    println!("\nD = {NOISE_ENVELOPE:e}, 2D = {:e}", 2.0 * NOISE_ENVELOPE);

    assert!(
        total.max_abs <= NOISE_ENVELOPE,
        "max |Δlogit| {} exceeds the noise envelope {NOISE_ENVELOPE}",
        total.max_abs
    );
    for (name, first, margin) in divergences {
        if let (Some(index), Some(margin)) = (first, margin) {
            assert!(
                margin <= 2.0 * NOISE_ENVELOPE,
                "{name}: greedy diverged at {index}, where the reference margin {margin} is not a near-tie (2D = {})",
                2.0 * NOISE_ENVELOPE
            );
        }
    }
}

/// The Q8 output head rests on this: the CPU reference's F32 head (the dequantized tied
/// `token_embd.weight`, Q8_0 in the GGUF) holds exactly q * d for every weight, so the Metal Q8
/// head computes with the same weight values and differs only in the order of operations.
#[test]
#[ignore = "reads the 1.7B GGUF's 311M-entry embedding table: run with --ignored"]
fn tied_head_f32_weights_are_exact_q8_products() {
    let path = Path::new(GGUF_PATH);
    assert!(path.exists(), "{GGUF_PATH} not found");
    let gguf = pyxis::gguf::GgufFile::parse(path).expect("parse GGUF");
    let f32_values = gguf.tensor_f32("token_embd.weight").expect("F32 embedding");
    let pyxis::weights::Weights::Int8 {
        data,
        scales,
        block_size,
        ..
    } = gguf
        .tensor_weights("token_embd.weight")
        .expect("Q8 embedding")
    else {
        panic!("token_embd.weight is not Q8_0");
    };
    assert_eq!(block_size, 32);
    assert_eq!(f32_values.len(), data.len());
    for (index, (&value, &q)) in f32_values.iter().zip(&data).enumerate() {
        // An 8-bit q times an f16 scale needs at most 8 + 11 significand bits: exact in f32.
        let exact = q as f64 * scales[index / block_size] as f64;
        assert_eq!(value as f64, exact, "weight {index} is not exactly q * d");
    }
    eprintln!(
        "all {} tied-head weights equal q * d exactly",
        f32_values.len()
    );
}
