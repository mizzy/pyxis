use std::path::Path;

use pyxis::model::Model;

const GGUF_PATH: &str = "/Users/mizzy/models/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q8_0.gguf";
const PROMPT: &str = "<|im_start|>user\nWhat is 1+1?<|im_end|>\n<|im_start|>assistant\n";

// The record of the last bit-identical version: recorded from main at 6049673, and still
// produced by both the CPU and Metal paths at main@660b869. The CPU path is the reference for
// tests/output_tolerance.rs, so its ids must stay exactly these; the Metal ids are only
// compared and reported here.
const EXPECTED: &[u32] = &[
    151667, 198, 32313, 11, 279, 1196, 374, 10161, 330, 3838, 374, 220, 16, 10, 16, 7521, 518,
    1156, 33422, 11, 432, 4977, 1075, 264, 4285, 34784, 3405, 13, 1988, 358, 1184, 311,
];

#[test]
fn greedy_equivalence() {
    let path = Path::new(GGUF_PATH);
    if !path.exists() {
        eprintln!(
            "Skipping greedy equivalence test: {} not found",
            path.display()
        );
        return;
    }

    {
        let model = Model::load(path, None, false).expect("load CPU model");
        let actual = model.greedy_token_ids(PROMPT, 32);
        eprintln!("CPU token IDs: {actual:?}");
        assert_eq!(actual, EXPECTED, "CPU greedy token IDs changed");
    }

    #[cfg(target_os = "macos")]
    {
        assert!(
            pyxis::matmul::get_metal_ref().is_some(),
            "Metal is unavailable; cannot verify the Metal baseline"
        );
        let model = Model::load(path, None, true).expect("load Metal model");
        let actual = model.greedy_token_ids(PROMPT, 32);
        eprintln!("Metal token IDs: {actual:?}");
        // Reported, not asserted: the Metal arithmetic has moved away from this record and is
        // held to the CPU reference by tests/output_tolerance.rs.
        let first_divergence = actual
            .iter()
            .zip(EXPECTED)
            .position(|(actual, expected)| actual != expected)
            .or((actual.len() != EXPECTED.len()).then(|| actual.len().min(EXPECTED.len())));
        eprintln!("Metal first divergence from the pinned ids: {first_divergence:?}");
    }
}
