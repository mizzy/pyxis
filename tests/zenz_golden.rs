use std::path::Path;

use pyxis::gguf::GgufFile;
use pyxis::model::Model;
use pyxis::tokenizer::PyxisTokenizer;

struct Candidate<'a> {
    text: &'a str,
    score: f64,
    token_count: usize,
}

struct GoldenLine<'a> {
    context: &'a str,
    reading: &'a str,
    candidates: Vec<Candidate<'a>>,
    greedy: &'a str,
}

fn parse_line(line: &str) -> Result<GoldenLine<'_>, String> {
    let columns: Vec<_> = line.split('\t').collect();
    let count: usize = columns
        .get(4)
        .ok_or("missing candidate count")?
        .parse()
        .map_err(|_| "invalid candidate count")?;
    if count == 0 || columns.len().checked_sub(6) != Some(count) {
        return Err("candidate count does not match columns".to_owned());
    }
    let candidates = columns[5..5 + count]
        .iter()
        .map(|column| {
            let mut parts = column.rsplitn(3, '=');
            let token_count = parts
                .next()
                .ok_or("missing token count")?
                .parse()
                .map_err(|_| "invalid token count")?;
            let score: f64 = parts
                .next()
                .ok_or("missing score")?
                .parse()
                .map_err(|_| "invalid score")?;
            if !score.is_finite() {
                return Err("non-finite candidate score".to_owned());
            }
            let text = parts.next().ok_or("missing candidate text")?;
            Ok(Candidate {
                text,
                score,
                token_count,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(GoldenLine {
        context: columns[0],
        reading: columns[1],
        candidates,
        greedy: columns[5 + count],
    })
}

fn normalize(text: &str) -> String {
    text.chars()
        .filter(|&c| c != '\n' && c != '\r')
        .map(|c| if c == ' ' { '\u{3000}' } else { c })
        .collect()
}

fn prompt(context: &str, reading: &str) -> String {
    let context = normalize(context);
    let reading: String = normalize(reading)
        .chars()
        .map(|c| {
            if ('\u{3041}'..='\u{3096}').contains(&c) {
                char::from_u32(c as u32 + 0x60).unwrap()
            } else {
                c
            }
        })
        .collect();
    let mut prompt = String::new();
    if !context.is_empty() {
        prompt.push('\u{EE02}');
        prompt.extend(
            context
                .chars()
                .skip(context.chars().count().saturating_sub(40)),
        );
    }
    prompt.push('\u{EE00}');
    prompt.push_str(&reading);
    prompt.push('\u{EE01}');
    prompt
}

fn log_probability(logits: &[f32], token: u32) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    f64::from(logits[token as usize]) - max - sum.ln()
}

#[derive(Default)]
struct Differences {
    count: usize,
    max: f64,
    sum: f64,
}

impl Differences {
    fn add(&mut self, difference: f64) {
        self.count += 1;
        self.max = self.max.max(difference);
        self.sum += difference;
    }

    fn mean(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.sum / self.count as f64
        }
    }
}

#[test]
#[ignore = "requires PYXIS_ZENZ_GGUF and PYXIS_ZENZ_GOLDEN"]
fn zenz_matches_llama_cpp_golden() {
    let model_path = std::env::var_os("PYXIS_ZENZ_GGUF")
        .expect("set PYXIS_ZENZ_GGUF to the zenz-v3.2-small GGUF file");
    let golden_path = std::env::var_os("PYXIS_ZENZ_GOLDEN")
        .expect("set PYXIS_ZENZ_GOLDEN to the llama.cpp golden TSV file");
    let limit = std::env::var("PYXIS_ZENZ_GOLDEN_LINES")
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .expect("PYXIS_ZENZ_GOLDEN_LINES must be a non-negative integer")
        })
        .unwrap_or(usize::MAX);
    let gguf = GgufFile::parse(Path::new(&model_path)).expect("parse zenz GGUF");
    let tokenizer = PyxisTokenizer::from_gguf(&gguf).expect("build zenz tokenizer");
    let model = Model::load(Path::new(&model_path), None, false).expect("load zenz on CPU");
    let tsv = std::fs::read_to_string(golden_path).expect("read golden TSV");
    let mut violations = Vec::new();
    let mut lines = 0;
    let mut swaps = 0;
    let mut greedy_mismatches = 0;
    let mut top_differences = Differences::default();
    let mut all_differences = Differences::default();
    for (index, line) in tsv
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.starts_with('#') && !line.is_empty())
        .take(limit)
    {
        lines += 1;
        let line_number = index + 1;
        let line = match parse_line(line) {
            Ok(line) => line,
            Err(error) => {
                violations.push(format!("line {line_number}: {error}"));
                continue;
            }
        };
        let prompt = prompt(line.context, line.reading);
        let mut actual_scores = Vec::new();
        let mut reference_top = 0;
        for (candidate_index, candidate) in line.candidates.iter().enumerate() {
            let text = normalize(candidate.text);
            let mut tokens = tokenizer.encode(&text);
            if tokens.len() != candidate.token_count {
                violations.push(format!(
                    "line {line_number}, {text:?}: token count {} != llama.cpp {}",
                    tokens.len(),
                    candidate.token_count
                ));
            }
            // The TSV token count excludes EOS; its score includes EOS.
            tokens.push(tokenizer.eos_token_id());
            let logits = model.teacher_forced_logits(&prompt, &tokens);
            let score = if logits.len() == tokens.len() {
                logits
                    .iter()
                    .zip(&tokens)
                    .map(|(logits, &token)| log_probability(logits, token))
                    .sum()
            } else {
                violations.push(format!(
                    "line {line_number}, {text:?}: candidate exceeds context length"
                ));
                f64::NEG_INFINITY
            };
            if !score.is_finite() {
                violations.push(format!(
                    "line {line_number}, {text:?}: non-finite score {score}"
                ));
            }
            actual_scores.push(score);
            all_differences.add((score - candidate.score).abs());
            if candidate.score > line.candidates[reference_top].score {
                reference_top = candidate_index;
            }
        }
        let actual_top = actual_scores
            .iter()
            .enumerate()
            .fold(0, |best, (index, &score)| {
                if score > actual_scores[best] {
                    index
                } else {
                    best
                }
            });
        if actual_top != reference_top {
            swaps += 1;
            let gap = line.candidates[reference_top].score - line.candidates[actual_top].score;
            eprintln!(
                "line {line_number}: top-1 swap {:?} -> {:?}, llama.cpp gap {gap:.6}",
                line.candidates[reference_top].text, line.candidates[actual_top].text
            );
            if gap >= 0.1 {
                violations.push(format!(
                    "line {line_number}: top-1 swap with llama.cpp score gap {gap:.6} >= 0.1"
                ));
            }
        }
        let difference =
            (actual_scores[reference_top] - line.candidates[reference_top].score).abs();
        top_differences.add(difference);
        if !difference.is_finite() || difference > 0.1 {
            violations.push(format!(
                "line {line_number}: top candidate score difference {difference:.6} > 0.1"
            ));
        }
        let greedy = tokenizer.decode(&model.greedy_token_ids(&prompt, 1024));
        let expected = normalize(line.greedy);
        if greedy != expected {
            greedy_mismatches += 1;
            eprintln!(
                "line {line_number}: greedy mismatch: Pyxis {greedy:?}, llama.cpp {expected:?}"
            );
        }
    }
    eprintln!(
        "zenz golden: lines={lines}, top-1 swaps={swaps}, top |difference| max={:.6} mean={:.6}, all |difference| max={:.6} mean={:.6}, greedy mismatches={greedy_mismatches}",
        top_differences.max,
        top_differences.mean(),
        all_differences.max,
        all_differences.mean()
    );
    assert!(
        violations.is_empty(),
        "{} golden violations:\n{}",
        violations.len(),
        violations.join("\n")
    );
}

#[test]
fn golden_prompt_normalizes_then_truncates_context_and_shifts_hiragana() {
    let context = format!("discard{} \n", "\u{96e8}".repeat(39));
    assert_eq!(
        prompt(&context, "\u{3041}\u{3096} \nA"),
        format!(
            "\u{EE02}{}\u{3000}\u{EE00}\u{30a1}\u{30f6}\u{3000}A\u{EE01}",
            "\u{96e8}".repeat(39)
        )
    );
    assert_eq!(prompt("\n", "\u{3042}"), "\u{EE00}\u{30a2}\u{EE01}");
}

#[test]
fn golden_tsv_parses_candidate_text_containing_equals() {
    let line = parse_line("\treading\tanswer\tkind\t1\ta=b=-1.25=3\tgreedy").unwrap();
    assert_eq!(line.candidates[0].text, "a=b");
    assert_eq!(line.candidates[0].score, -1.25);
    assert_eq!(line.candidates[0].token_count, 3);
    assert!(parse_line("\treading\tanswer\tkind\t2\ta=-1=1\tgreedy").is_err());
}

#[test]
fn golden_log_probability_is_stable_for_large_logits() {
    assert!((log_probability(&[1000.0, 1000.0], 1) + 2.0_f64.ln()).abs() < 1e-12);
}
