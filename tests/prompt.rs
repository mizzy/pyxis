mod common;

use std::path::Path;
use std::sync::Arc;

use common::{GGUF_PATH, teacher_forced_score};
use pyxis::model::Model;
use pyxis::tokenizer::PyxisTokenizer;

const PROMPT: &str = "日本の首都は";
const CANDIDATES: &[&str] = &["東京", "京都です。", "大阪にあります。"];

fn qwen3_scores(use_metal: bool) {
    let path = Path::new(GGUF_PATH);
    if !path.exists() {
        eprintln!("Skipping Qwen3 scoring test: {} not found", path.display());
        return;
    }
    #[cfg(target_os = "macos")]
    if use_metal {
        assert!(
            pyxis::matmul::get_metal_ref().is_some(),
            "Metal is unavailable"
        );
    }
    let tokenizer = PyxisTokenizer::load(&path.parent().unwrap().join("tokenizer.json")).unwrap();
    let model = Arc::new(Model::load(path, None, use_metal).unwrap());
    let mut prompt = model.prompt(PROMPT).unwrap();
    let scores = prompt.score(CANDIDATES).unwrap();
    let backend = if use_metal { "Metal" } else { "CPU" };
    let mut max_abs = 0.0_f64;
    let mut max_per_token = 0.0_f64;
    let mut compare = |candidate: &str, actual: f64| {
        let expected = teacher_forced_score(&model, &tokenizer, PROMPT, candidate);
        let count = tokenizer.encode(candidate).len() + 1;
        let difference = (actual - expected).abs();
        max_abs = max_abs.max(difference);
        max_per_token = max_per_token.max(difference / count as f64);
        eprintln!(
            "Qwen3 {backend} scoring vs teacher forcing: predictions={count}, |difference|={difference:.9e}, per token={:.9e}",
            difference / count as f64,
        );
        // CPU arithmetic is unchanged. Metal uses batched kernels instead of mat-vecs.
        // Pending measurement on a Metal device, allow 1e-3 per prediction: slightly above
        // 2D for D=4.067421e-4 in output_tolerance.rs (log-softmax can amplify by 2).
        let tolerance = if use_metal { 1e-3 * count as f64 } else { 1e-5 };
        assert!(
            difference <= tolerance,
            "{backend}: {difference:e} > {tolerance:e}"
        );
    };
    for (&candidate, &score) in CANDIDATES.iter().zip(&scores) {
        compare(candidate, score);
    }
    assert_eq!(prompt.score(CANDIDATES).unwrap(), scores);
    assert_eq!(
        prompt
            .score(&[CANDIDATES[2], CANDIDATES[0], CANDIDATES[1]])
            .unwrap(),
        [scores[2], scores[0], scores[1]]
    );
    assert!(prompt.score(&[CANDIDATES[0], ""]).is_err());
    for (&candidate, &score) in CANDIDATES.iter().zip(&scores) {
        assert_eq!(prompt.score(&[candidate]).unwrap(), [score]);
    }
    if use_metal {
        let long = "東京都の人口について説明します。".repeat(8);
        assert!(
            tokenizer.encode(&long).len() > 64,
            "must exceed Metal headroom"
        );
        let grown = prompt
            .score(&[CANDIDATES[0], &long, CANDIDATES[1]])
            .unwrap();
        assert_eq!([grown[0], grown[2]], [scores[0], scores[1]]);
        compare(&long, grown[1]);
        assert_eq!(prompt.score(&[&long]).unwrap(), [grown[1]]);
        assert_eq!(prompt.score(CANDIDATES).unwrap(), scores);
    }
    eprintln!(
        "Qwen3 {backend} scoring maximum: |difference|={max_abs:.9e}, per token={max_per_token:.9e}"
    );
}

#[test]
fn qwen3_cpu_prompt_scores_match_teacher_forcing() {
    qwen3_scores(false);
}

#[cfg(target_os = "macos")]
#[test]
fn qwen3_metal_prompt_scores_match_teacher_forcing_and_grow_capacity() {
    qwen3_scores(true);
}
