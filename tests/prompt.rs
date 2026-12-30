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
    let compare = |candidate: &str, actual: f64| {
        let expected = teacher_forced_score(&model, &tokenizer, PROMPT, candidate);
        let count = tokenizer.encode(candidate).len() + 1;
        let difference = (actual - expected).abs();
        eprintln!(
            "Qwen3 {backend} scoring vs teacher forcing: predictions={count}, |difference|={difference:.9e}"
        );
        // On Apple M4 Max with Qwen3-1.7B Q8_0, short candidates matched exactly;
        // an 81-prediction candidate differed by 1.14e-5 total (1.4e-7 per prediction).
        let tolerance = if use_metal { 1e-5 * count as f64 } else { 1e-5 };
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
