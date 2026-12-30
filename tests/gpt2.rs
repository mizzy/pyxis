mod common;

use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use pyxis::gguf::GgufValue;
use pyxis::model::Model;
use pyxis::tokenizer::PyxisTokenizer;

const HIDDEN: usize = 8;
const HEADS: usize = 2;
const FFN: usize = 12;
const LAYERS: usize = 2;
const CONTEXT: usize = 8;
const VOCAB: usize = 5;
const EPS: f64 = 1e-2;

struct Tensor {
    name: String,
    dims: Vec<usize>,
    values: Vec<f32>,
}

struct Fixture {
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<Tensor>,
}

impl Fixture {
    fn new() -> Self {
        let mut metadata = vec![(
            "general.architecture".to_owned(),
            GgufValue::String("gpt2".to_owned()),
        )];
        for (key, value) in [
            ("block_count", LAYERS),
            ("context_length", CONTEXT),
            ("embedding_length", HIDDEN),
            ("feed_forward_length", FFN),
            ("attention.head_count", HEADS),
        ] {
            metadata.push((format!("gpt2.{key}"), GgufValue::U32(value as u32)));
        }
        metadata.push((
            "gpt2.attention.layer_norm_epsilon".to_owned(),
            GgufValue::F32(EPS as f32),
        ));
        for (key, value) in [
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "gpt2-small-japanese-char"),
        ] {
            metadata.push((key.to_owned(), GgufValue::String(value.to_owned())));
        }
        metadata.push((
            "tokenizer.ggml.tokens".to_owned(),
            GgufValue::Array(
                ["</s>", "a", "b", "c", "d"]
                    .map(|text| GgufValue::String(text.to_owned()))
                    .to_vec(),
            ),
        ));
        metadata.push((
            "tokenizer.ggml.token_type".to_owned(),
            GgufValue::Array([3, 1, 1, 1, 1].map(GgufValue::I32).to_vec()),
        ));
        metadata.push(("tokenizer.ggml.merges".to_owned(), GgufValue::Array(vec![])));
        let mut fixture = Self {
            metadata,
            tensors: vec![],
        };
        fixture.add("token_embd.weight", &[HIDDEN, VOCAB]);
        fixture.add("position_embd.weight", &[HIDDEN, CONTEXT]);
        fixture.add("output_norm.weight", &[HIDDEN]);
        fixture.add("output_norm.bias", &[HIDDEN]);
        fixture.add("output.weight", &[HIDDEN, VOCAB]);
        for layer in 0..LAYERS {
            for norm in ["attn_norm", "ffn_norm"] {
                fixture.add(&format!("blk.{layer}.{norm}.weight"), &[HIDDEN]);
                fixture.add(&format!("blk.{layer}.{norm}.bias"), &[HIDDEN]);
            }
            for (name, input, output) in [
                ("attn_qkv", HIDDEN, 3 * HIDDEN),
                ("attn_output", HIDDEN, HIDDEN),
                ("ffn_up", HIDDEN, FFN),
                ("ffn_down", FFN, HIDDEN),
            ] {
                fixture.add(&format!("blk.{layer}.{name}.weight"), &[input, output]);
                fixture.add(&format!("blk.{layer}.{name}.bias"), &[output]);
            }
        }
        fixture
    }

    fn add(&mut self, name: &str, dims: &[usize]) {
        let seed = self.tensors.len() * 13;
        let is_norm_weight = name.contains("norm.weight");
        let values = (0..dims.iter().product())
            .map(|i| {
                let value = (((i * 17 + seed + i * i * 3) % 41) as f32 - 20.0) * 0.025;
                if is_norm_weight { value + 1.0 } else { value }
            })
            .collect();
        self.tensors.push(Tensor {
            name: name.to_owned(),
            dims: dims.to_vec(),
            values,
        });
    }

    fn tensor(&self, name: &str) -> &[f32] {
        &self.tensors.iter().find(|t| t.name == name).unwrap().values
    }

    fn always_generate(&mut self, token_id: usize) {
        for tensor in &mut self.tensors {
            match tensor.name.as_str() {
                "output_norm.weight" => tensor.values.fill(0.0),
                "output_norm.bias" => tensor.values.fill(1.0),
                "output.weight" => {
                    tensor.values.fill(0.0);
                    tensor.values[token_id * HIDDEN..(token_id + 1) * HIDDEN].fill(25.0);
                }
                _ => {}
            }
        }
    }

    fn write(&self, dir: &Path) -> PathBuf {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            write_string(&mut bytes, key);
            let kind = match value {
                GgufValue::U32(_) => 4u32,
                GgufValue::F32(_) => 6,
                GgufValue::String(_) => 8,
                GgufValue::Array(_) => 9,
                _ => panic!("unsupported fixture metadata"),
            };
            bytes.extend_from_slice(&kind.to_le_bytes());
            match value {
                GgufValue::U32(value) => bytes.extend_from_slice(&value.to_le_bytes()),
                GgufValue::F32(value) => bytes.extend_from_slice(&value.to_le_bytes()),
                GgufValue::String(value) => write_string(&mut bytes, value),
                GgufValue::Array(values) => {
                    let kind: u32 = if key.ends_with("token_type") { 5 } else { 8 };
                    bytes.extend_from_slice(&kind.to_le_bytes());
                    bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
                    for value in values {
                        match value {
                            GgufValue::String(value) => write_string(&mut bytes, value),
                            GgufValue::I32(value) => bytes.extend_from_slice(&value.to_le_bytes()),
                            _ => panic!("unsupported fixture array element"),
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
        let mut data = Vec::new();
        for tensor in &self.tensors {
            data.resize(data.len().next_multiple_of(32), 0);
            write_string(&mut bytes, &tensor.name);
            bytes.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for &dim in &tensor.dims {
                bytes.extend_from_slice(&(dim as u64).to_le_bytes());
            }
            bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
            bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
            for value in &tensor.values {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend_from_slice(&data);
        let path = dir.join("tiny.gguf");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    // Independent scalar f64 reference: no engine math, cache, or QKV splitting.
    fn naive_logits(&self, tokens: &[usize]) -> Vec<f64> {
        let linear = |x: &[f64], name: &str| -> Vec<f64> {
            let weight = self.tensor(&format!("{name}.weight"));
            let bias = self.tensor(&format!("{name}.bias"));
            weight
                .chunks_exact(x.len())
                .zip(bias)
                .map(|(row, &bias)| {
                    f64::from(bias)
                        + row
                            .iter()
                            .zip(x)
                            .map(|(&w, x)| f64::from(w) * x)
                            .sum::<f64>()
                })
                .collect()
        };
        let norm = |x: &[f64], name: &str| -> Vec<f64> {
            let mean = x.iter().sum::<f64>() / HIDDEN as f64;
            let var = x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / HIDDEN as f64;
            x.iter()
                .zip(self.tensor(&format!("{name}.weight")))
                .zip(self.tensor(&format!("{name}.bias")))
                .map(|((&x, &w), &b)| (x - mean) / (var + EPS).sqrt() * f64::from(w) + f64::from(b))
                .collect()
        };
        let mut x: Vec<Vec<f64>> = tokens
            .iter()
            .enumerate()
            .map(|(pos, &id)| {
                (0..HIDDEN)
                    .map(|d| {
                        f64::from(self.tensor("token_embd.weight")[id * HIDDEN + d])
                            + f64::from(self.tensor("position_embd.weight")[pos * HIDDEN + d])
                    })
                    .collect()
            })
            .collect();
        for layer in 0..LAYERS {
            let prefix = format!("blk.{layer}");
            let qkv: Vec<_> = x
                .iter()
                .map(|x| {
                    linear(
                        &norm(x, &format!("{prefix}.attn_norm")),
                        &format!("{prefix}.attn_qkv"),
                    )
                })
                .collect();
            for (pos, x) in x.iter_mut().enumerate() {
                let mut attended = vec![0.0; HIDDEN];
                for head in 0..HEADS {
                    let head_dim = HIDDEN / HEADS;
                    let start = head * head_dim;
                    let mut scores: Vec<_> = (0..=pos)
                        .map(|key| {
                            (start..start + head_dim)
                                .map(|d| qkv[pos][d] * qkv[key][HIDDEN + d])
                                .sum::<f64>()
                                / (head_dim as f64).sqrt()
                        })
                        .collect();
                    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    for score in &mut scores {
                        *score = (*score - max).exp();
                    }
                    let sum: f64 = scores.iter().sum();
                    for (key, score) in scores.iter().enumerate() {
                        for d in start..start + head_dim {
                            attended[d] += score / sum * qkv[key][2 * HIDDEN + d];
                        }
                    }
                }
                for (x, value) in x
                    .iter_mut()
                    .zip(linear(&attended, &format!("{prefix}.attn_output")))
                {
                    *x += value;
                }
                let mut up = linear(
                    &norm(x, &format!("{prefix}.ffn_norm")),
                    &format!("{prefix}.ffn_up"),
                );
                for value in &mut up {
                    *value = 0.5
                        * *value
                        * (1.0
                            + ((2.0 / std::f64::consts::PI).sqrt()
                                * (*value + 0.044715 * value.powi(3)))
                            .tanh());
                }
                for (x, value) in x.iter_mut().zip(linear(&up, &format!("{prefix}.ffn_down"))) {
                    *x += value;
                }
            }
        }
        let hidden = norm(x.last().unwrap(), "output_norm");
        self.tensor("output.weight")
            .as_chunks::<HIDDEN>()
            .0
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&hidden)
                    .map(|(&w, x)| f64::from(w) * x)
                    .sum()
            })
            .collect()
    }
}

fn write_string(bytes: &mut Vec<u8>, text: &str) {
    bytes.extend_from_slice(&(text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(text.as_bytes());
}

fn assert_close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!((f64::from(a) - e).abs() < 3e-6, "logit {i}: {a} != {e}");
    }
}

#[test]
fn gpt2_loads_without_tokenizer_json_and_matches_naive_forward() {
    let fixture = Fixture::new();
    let dir = tempfile::tempdir().unwrap();
    let path = fixture.write(dir.path());
    let model = Model::load(&path, None, false).expect("load GPT-2 GGUF");
    for (prompt, ids) in [
        ("a", vec![1]),
        ("abc", vec![1, 2, 3]),
        ("dcab", vec![4, 3, 1, 2]),
    ] {
        let logits = model.teacher_forced_logits(prompt, &[1]);
        assert_close(&logits[0], &fixture.naive_logits(&ids));
    }
    // An unrelated, invalid tokenizer.json must not affect GPT-2 GGUF loading.
    std::fs::write(dir.path().join("tokenizer.json"), "invalid json").unwrap();
    Model::load(&path, None, false).expect("use embedded tokenizer");
}

#[test]
fn gpt2_incremental_logits_match_longer_prefills() {
    let fixture = Fixture::new();
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&fixture.write(dir.path()), None, false).unwrap();
    let incremental = model.teacher_forced_logits("ab", &[3, 4, 1]);
    for (i, prompt) in ["ab", "abc", "abcd"].iter().enumerate() {
        let full = model.teacher_forced_logits(prompt, &[1]);
        assert_close(
            &incremental[i],
            &full[0].iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
        );
    }
}

#[test]
fn gpt2_rejects_metal_explicitly() {
    let dir = tempfile::tempdir().unwrap();
    let error = Model::load(&Fixture::new().write(dir.path()), None, true)
        .err()
        .expect("reject Metal");
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert_eq!(error.to_string(), "GPT-2 on Metal is not supported yet");
}

#[test]
fn gpt2_rejects_quantization_explicitly() {
    let fixture = Fixture::new();
    let dir = tempfile::tempdir().unwrap();
    let path = fixture.write(dir.path());
    for mode in ["int8", "int4"] {
        let error = Model::load(&path, Some(mode), false)
            .err()
            .expect("reject GPT-2 quantization");
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.to_string().contains("GPT-2 quantization"));
    }
}

#[test]
fn gpt2_rejects_missing_and_mis_sized_tensors() {
    let names: Vec<_> = Fixture::new().tensors.into_iter().map(|t| t.name).collect();
    for name in names {
        for missing in [true, false] {
            let mut fixture = Fixture::new();
            if missing {
                fixture.tensors.retain(|t| t.name != name);
            } else {
                let tensor = fixture.tensors.iter_mut().find(|t| t.name == name).unwrap();
                tensor.dims[0] -= 1;
                tensor.values.truncate(tensor.dims.iter().product());
            }
            let dir = tempfile::tempdir().unwrap();
            let error = Model::load(&fixture.write(dir.path()), None, false)
                .err()
                .unwrap_or_else(|| panic!("accepted malformed tensor {name}, missing={missing}"));
            assert_eq!(error.kind(), ErrorKind::InvalidData, "{name}: {error}");
            assert!(error.to_string().contains(&name), "{name}: {error}");
        }
    }
}

#[test]
fn gpt2_rejects_invalid_config_and_tensor_shapes() {
    for (key, value) in [
        ("attention.head_count", 0),
        ("attention.head_count", 3),
        ("embedding_length", 0),
        ("context_length", 0),
        ("feed_forward_length", 0),
        ("block_count", 0),
    ] {
        let mut fixture = Fixture::new();
        let entry = fixture
            .metadata
            .iter_mut()
            .find(|(k, _)| k == &format!("gpt2.{key}"))
            .unwrap();
        entry.1 = GgufValue::U32(value);
        let dir = tempfile::tempdir().unwrap();
        let error = Model::load(&fixture.write(dir.path()), None, false)
            .err()
            .expect("reject invalid config");
        assert_eq!(error.kind(), ErrorKind::InvalidData, "{key}: {error}");
    }
    let mut fixture = Fixture::new();
    fixture
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.ffn_up.weight")
        .unwrap()
        .dims
        .reverse();
    let dir = tempfile::tempdir().unwrap();
    let error = Model::load(&fixture.write(dir.path()), None, false)
        .err()
        .expect("reject transposed shape");
    assert_eq!(error.kind(), ErrorKind::InvalidData);
}

#[test]
fn gpt2_generation_stops_at_context_length() {
    let mut fixture = Fixture::new();
    fixture.always_generate(1);
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&fixture.write(dir.path()), None, false).unwrap();
    for prompt_len in [0, 1, CONTEXT - 1, CONTEXT] {
        let prompt = "a".repeat(prompt_len);
        let remaining = if prompt_len == 0 {
            0
        } else {
            CONTEXT.saturating_sub(prompt_len)
        };
        assert_eq!(model.greedy_token_ids(&prompt, 100), vec![1; remaining]);
        assert_eq!(model.generate(&prompt, 100), "a".repeat(remaining));
        assert_eq!(model.benchmark(&prompt, 100).decode_tokens, remaining);
    }
    assert!(model.greedy_token_ids("a", 0).is_empty());
    assert!(model.generate("a", 0).is_empty());
    assert!(model.greedy_with_logits("a", 0).0.is_empty());
    assert!(model.teacher_forced_logits("a", &[]).is_empty());
    assert_eq!(model.benchmark("aaaaaaaa", 0).decode_tokens, 0);
}

#[test]
fn gpt2_logits_allow_exact_context_fit() {
    let mut fixture = Fixture::new();
    fixture.always_generate(1);
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&fixture.write(dir.path()), None, false).unwrap();
    for prompt_len in [1, CONTEXT - 1, CONTEXT] {
        let prompt = "a".repeat(prompt_len);
        let num_tokens = CONTEXT - prompt_len + 1;
        let (tokens, logits) = model.greedy_with_logits(&prompt, num_tokens);
        assert_eq!(tokens, vec![1; num_tokens]);
        assert_eq!(logits.len(), num_tokens);
        assert_eq!(model.teacher_forced_logits(&prompt, &tokens), logits);
    }
    assert!(model.greedy_with_logits("", 1).0.is_empty());
    assert!(model.teacher_forced_logits("", &[1]).is_empty());
}

#[test]
#[should_panic(expected = "context length 8 exceeded")]
fn gpt2_greedy_logits_reject_one_position_over_context() {
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&Fixture::new().write(dir.path()), None, false).unwrap();
    model.greedy_with_logits(&"a".repeat(CONTEXT), 2);
}

#[test]
#[should_panic(expected = "context length 8 exceeded")]
fn gpt2_teacher_forcing_rejects_one_position_over_context() {
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&Fixture::new().write(dir.path()), None, false).unwrap();
    model.teacher_forced_logits(&"a".repeat(CONTEXT), &[1, 1]);
}

#[test]
#[should_panic(expected = "prompt length 9 exceeds context length 8")]
fn gpt2_generate_rejects_overlong_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&Fixture::new().write(dir.path()), None, false).unwrap();
    model.generate(&"a".repeat(CONTEXT + 1), 100);
}

#[test]
#[should_panic(expected = "prompt length 9 exceeds context length 8")]
fn gpt2_greedy_token_ids_rejects_overlong_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&Fixture::new().write(dir.path()), None, false).unwrap();
    model.greedy_token_ids(&"a".repeat(CONTEXT + 1), 0);
}

#[test]
#[should_panic(expected = "prompt length 9 exceeds context length 8")]
fn gpt2_benchmark_rejects_overlong_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&Fixture::new().write(dir.path()), None, false).unwrap();
    model.benchmark(&"a".repeat(CONTEXT + 1), 100);
}

#[test]
fn gpt2_generation_stops_at_eos() {
    let mut fixture = Fixture::new();
    fixture.always_generate(0);
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&fixture.write(dir.path()), None, false).unwrap();
    assert!(model.generate("a", 4).is_empty());
    assert!(model.greedy_token_ids("a", 4).is_empty());
    assert_eq!(model.benchmark("a", 4).decode_tokens, 0);
}

#[test]
fn gpt2_generation_is_greedy_and_repeatable() {
    let mut fixture = Fixture::new();
    fixture.always_generate(1);
    for value in &mut fixture
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name == "output.weight")
        .unwrap()
        .values
    {
        *value *= 0.001;
    }
    let dir = tempfile::tempdir().unwrap();
    let model = Model::load(&fixture.write(dir.path()), None, false).unwrap();
    assert_eq!(model.greedy_token_ids("a", 4), [1; 4]);
    for _ in 0..3 {
        assert_eq!(model.generate("a", 4), "aaaa");
        assert_eq!(model.benchmark("a", 4).decode_tokens, 4);
    }
}

#[test]
fn gpt2_rejects_invalid_epsilon() {
    for epsilon in [0.0, -0.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut fixture = Fixture::new();
        fixture
            .metadata
            .iter_mut()
            .find(|(key, _)| key == "gpt2.attention.layer_norm_epsilon")
            .unwrap()
            .1 = GgufValue::F32(epsilon);
        let dir = tempfile::tempdir().unwrap();
        let error = Model::load(&fixture.write(dir.path()), None, false)
            .err()
            .expect("reject invalid epsilon");
        assert_eq!(error.kind(), ErrorKind::InvalidData);
        assert!(error.to_string().contains("layer norm epsilon"));
    }
}

#[test]
fn gpt2_rejects_tokenizer_embedding_vocabulary_mismatch() {
    for vocab_size in [VOCAB - 1, VOCAB + 1] {
        let mut fixture = Fixture::new();
        let tensor = fixture
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == "token_embd.weight")
            .unwrap();
        tensor.dims[1] = vocab_size;
        tensor.values.resize(HIDDEN * vocab_size, 0.0);
        let dir = tempfile::tempdir().unwrap();
        let error = Model::load(&fixture.write(dir.path()), None, false)
            .err()
            .expect("reject vocabulary mismatch");
        assert_eq!(error.kind(), ErrorKind::InvalidData);
        assert!(error.to_string().contains("token_embd.weight"));
    }
}

#[test]
fn gpt2_cli_accepts_gguf_prompt_and_benchmark() {
    let mut fixture = Fixture::new();
    fixture.always_generate(1);
    let dir = tempfile::tempdir().unwrap();
    let path = fixture.write(dir.path());
    let output = Command::new(env!("CARGO_BIN_EXE_pyxis"))
        .arg(&path)
        .arg("abc")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "aaaaa\n");
    let output = Command::new(env!("CARGO_BIN_EXE_pyxis"))
        .arg(&path)
        .args(["abc", "--bench", "--bench-tokens", "20"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("Decode:      5 tokens"));
}

#[test]
fn model_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Model>();
    assert_send_sync::<pyxis::prompt::Prompt>();
}

#[test]
fn gpt2_prompt_scores_match_teacher_forcing_and_reuse_the_cache() {
    let dir = tempfile::tempdir().unwrap();
    let path = Fixture::new().write(dir.path());
    let model = Arc::new(Model::load(&path, None, false).unwrap());
    let tokenizer =
        PyxisTokenizer::from_gguf(&pyxis::gguf::GgufFile::parse(&path).unwrap()).unwrap();
    let text = "ab";
    let candidates = ["a", "bcd", "dc", "abcdab"];
    let expected: Vec<_> = candidates
        .iter()
        .map(|candidate| common::teacher_forced_score(&model, &tokenizer, text, candidate))
        .collect();
    let mut prompt = model.prompt(text).unwrap();
    let actual = prompt.score(&candidates).unwrap();
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }
    assert_eq!(prompt.score(&candidates).unwrap(), actual);
    let reordered = [candidates[3], candidates[1], candidates[0], candidates[2]];
    assert_eq!(
        prompt.score(&reordered).unwrap(),
        [actual[3], actual[1], actual[0], actual[2]]
    );
    assert!(prompt.score(&["c", ""]).is_err());
    assert!(prompt.score(&["c", "abcdabc"]).is_err());
    assert!(prompt.score(&[]).unwrap().is_empty());
    assert_eq!(prompt.score(&candidates).unwrap(), actual);
    for (&candidate, score) in candidates.iter().zip(actual) {
        assert_eq!(prompt.score(&[candidate]).unwrap(), [score]);
    }
    // The handle owns its model and can be stored without a lifetime parameter.
    drop(model);
    assert!(prompt.score(&["d"]).unwrap()[0].is_finite());
}

#[test]
fn gpt2_prompt_scoring_validates_inputs_without_disclosing_text() {
    let dir = tempfile::tempdir().unwrap();
    let path = Fixture::new().write(dir.path());
    let model = Arc::new(Model::load(&path, None, false).unwrap());
    for text in ["", "xyz", " \n", "abcdabcda"] {
        let error = model.prompt(text).err().expect("reject invalid prompt");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        if !text.is_empty() {
            assert!(!error.to_string().contains(text), "input leaked: {error}");
        }
    }
    let private_prompt = "dcab";
    let mut prompt = model.prompt(private_prompt).unwrap();
    let baseline = prompt.score(&["bcd"]).unwrap();
    for text in ["", "xyz", " \n", "cabcabc"] {
        let error = prompt.score(&["a", text, "b"]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let message = error.to_string();
        assert!(
            message.contains("candidate 1"),
            "missing input index: {message}"
        );
        assert!(
            !message.contains(private_prompt),
            "prompt leaked: {message}"
        );
        if !text.is_empty() {
            assert!(!message.contains(text), "candidate leaked: {message}");
        }
        assert_eq!(prompt.score(&["bcd"]).unwrap(), baseline);
    }
    let mut full_prompt = model.prompt("abcdabcd").unwrap();
    assert!(full_prompt.score(&[]).unwrap().is_empty());
    let error = full_prompt.score(&["a"]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}

#[test]
fn gpt2_prompt_scoring_passes_text_through_and_tokenizes_separately() {
    let mut fixture = Fixture::new();
    let GgufValue::Array(tokens) = &mut fixture
        .metadata
        .iter_mut()
        .find(|(key, _)| key == "tokenizer.ggml.tokens")
        .unwrap()
        .1
    else {
        unreachable!()
    };
    tokens[4] = GgufValue::String("ab".to_owned());
    fixture
        .metadata
        .iter_mut()
        .find(|(key, _)| key == "tokenizer.ggml.merges")
        .unwrap()
        .1 = GgufValue::Array(vec![GgufValue::String("a b".to_owned())]);
    let dir = tempfile::tempdir().unwrap();
    let path = fixture.write(dir.path());
    let model = Arc::new(Model::load(&path, None, false).unwrap());
    let tokenizer =
        PyxisTokenizer::from_gguf(&pyxis::gguf::GgufFile::parse(&path).unwrap()).unwrap();
    assert_eq!(tokenizer.encode("ab"), [4]);
    let mut prompt = model.prompt("a").unwrap();
    let actual = prompt.score(&["b", " ab "]).unwrap();
    for (&candidate, score) in ["b", " ab "].iter().zip(actual) {
        let expected = common::teacher_forced_score(&model, &tokenizer, "a", candidate);
        assert!((score - expected).abs() < 1e-5);
    }
}

#[test]
fn gpt2_prompt_scoring_includes_eos_at_the_context_boundary() {
    let mut fixture = Fixture::new();
    fixture.always_generate(1);
    let dir = tempfile::tempdir().unwrap();
    let path = fixture.write(dir.path());
    let model = Arc::new(Model::load(&path, None, false).unwrap());
    let mut prompt = model.prompt("a").unwrap();
    let fits = "a".repeat(CONTEXT - 1);
    let score = prompt.score(&[&fits]).unwrap()[0];
    // Eight predictions: seven candidate tokens and EOS; EOS is scored, never fed.
    let expected = -200.0 - CONTEXT as f64 * (1.0 + 4.0 * (-200.0_f64).exp()).ln();
    assert!((score - expected).abs() < 1e-10, "{score} != {expected}");
    let error = prompt.score(&[&"a".repeat(CONTEXT)]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(prompt.score(&[&fits]).unwrap(), [score]);
}

#[test]
fn gpt2_prompt_scoring_is_silent() {
    // A subprocess captures both streams without changing the test process's descriptors.
    const CHILD: &str = "PYXIS_SCORING_SILENCE_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let dir = tempfile::tempdir().unwrap();
        let path = Fixture::new().write(dir.path());
        let model = Arc::new(Model::load(&path, None, false).unwrap());
        assert!(model.prompt("xyz").is_err());
        let mut prompt = model.prompt("ab").unwrap();
        prompt.score(&["a", "bcd"]).unwrap();
        assert!(prompt.score(&["a", "xyz"]).is_err());
        prompt.score(&["c"]).unwrap();
        std::process::exit(0);
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "gpt2_prompt_scoring_is_silent",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    // libtest announces the test before entering it; the scoring API emits nothing.
    assert_eq!(
        String::from_utf8(output.stdout).unwrap().trim(),
        "running 1 test"
    );
    assert!(
        output.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
