//! Measures the fp-noise envelope D used by `tests/output_tolerance.rs`.
//!
//! The CPU reference is re-run teacher-forced on its own greedy tokens with every op output
//! moved by a seeded ±1 ulp (`pyxis::fp_noise`). The largest resulting |Δlogit| is how far the
//! logits move under rounding-level differences in every op: the size of error that any
//! implementation whose ops are correct to rounding can produce.
//!
//! Run (slow, CPU only; enables process-global noise, so it lives alone in this binary):
//! `cargo test --release --test fp_noise_envelope -- --ignored --nocapture`

mod common;

use common::{GGUF_PATH, LogitStats, PROMPTS, margin, tolerance_tokens};
use pyxis::model::Model;
use std::path::Path;

const SEEDS: u64 = 8;

#[test]
#[ignore = "measurement tool: run explicitly with --ignored --nocapture"]
fn measure_fp_noise_envelope() {
    let path = Path::new(GGUF_PATH);
    assert!(path.exists(), "{GGUF_PATH} not found");
    let model = Model::load(path, None, false).expect("load CPU model");

    let mut total = LogitStats::default();
    let mut margins = Vec::new();
    println!("{}", LogitStats::HEADER);
    let num_tokens = tolerance_tokens();
    let only = std::env::var("PYXIS_ENVELOPE_PROMPT").ok();
    for (name, prompt) in PROMPTS {
        if only.as_deref().is_some_and(|only| only != *name) {
            continue;
        }
        pyxis::fp_noise::disable();
        let (tokens, reference) = model.greedy_with_logits(prompt, num_tokens);
        margins.extend(reference.iter().map(|logits| margin(logits)));
        let mut stats = LogitStats::default();
        for seed in 1..=SEEDS {
            pyxis::fp_noise::enable(seed);
            let noisy = model.teacher_forced_logits(prompt, &tokens);
            pyxis::fp_noise::disable();
            for (r, n) in reference.iter().zip(&noisy) {
                stats.add(r, n);
            }
        }
        println!("{}", stats.row(name));
        println!("{}", stats.quantile_row(name));
        total.merge(&stats);
    }
    println!("{}", total.row("all"));
    let envelope = total.max_abs;
    let near_ties = margins.iter().filter(|&&m| m <= 2.0 * envelope).count();
    println!(
        "fp-noise envelope D = max |Δlogit| = {envelope:e} ({SEEDS} seeds, {} positions in all)",
        margins.len()
    );
    println!(
        "reference positions with margin <= 2D (near-ties): {near_ties}/{}",
        margins.len()
    );
}
