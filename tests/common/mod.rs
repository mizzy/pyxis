//! Shared prompt set and logit-comparison metrics for the output-tolerance tests.
#![allow(dead_code)]

pub const GGUF_PATH: &str = "/Users/mizzy/models/Qwen3-1.7B-GGUF/Qwen3-1.7B-Q8_0.gguf";

pub fn log_probability(logits: &[f32], token: u32) -> f64 {
    let max = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    f64::from(logits[token as usize]) - max - sum.ln()
}

pub fn teacher_forced_score(
    model: &pyxis::model::Model,
    tokenizer: &pyxis::tokenizer::PyxisTokenizer,
    prompt: &str,
    candidate: &str,
) -> f64 {
    let mut tokens = tokenizer.encode(candidate);
    tokens.push(tokenizer.eos_token_id());
    let logits = model.teacher_forced_logits(prompt, &tokens);
    assert_eq!(logits.len(), tokens.len());
    logits
        .iter()
        .zip(tokens)
        .map(|(row, token)| log_probability(row, token))
        .sum()
}

/// Tokens generated per prompt by the CPU reference. D was measured over these positions.
pub const NUM_TOKENS: usize = 128;

/// NUM_TOKENS, or PYXIS_TOLERANCE_TOKENS for longer report runs (e.g. 512).
pub fn tolerance_tokens() -> usize {
    std::env::var("PYXIS_TOLERANCE_TOKENS")
        .ok()
        .map(|value| {
            value
                .parse()
                .expect("PYXIS_TOLERANCE_TOKENS must be a count")
        })
        .unwrap_or(NUM_TOKENS)
}

pub const PROMPTS: &[(&str, &str)] = &[
    (
        "chat-math",
        "<|im_start|>user\nWhat is 1+1?<|im_end|>\n<|im_start|>assistant\n",
    ),
    ("code", "fn fibonacci(n: u64) -> u64 {\n"),
    ("japanese", "日本の首都は"),
    ("prose", "The history of the printing press begins"),
    ("list", "Shopping list:\n1. apples\n2. bananas\n3."),
    (
        "passage",
        "Photosynthesis is the process by which green plants, algae and some bacteria convert \
         light energy into chemical energy. During this process, carbon dioxide and water are \
         combined, using the energy of sunlight, to produce glucose and oxygen. The reaction \
         takes place mainly in the chloroplasts of leaf cells, which contain the pigment \
         chlorophyll. Chlorophyll absorbs red and blue light most strongly and reflects green \
         light, which is why leaves look green. The glucose produced is used by the plant for \
         energy and growth, while the oxygen is released into the atmosphere. In summary,",
    ),
];

pub fn top_k(logits: &[f32], k: usize) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    indices.select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
    let mut top = indices[..k].to_vec();
    top.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    top
}

/// top1 − top2 of the reference logits: how far the greedy choice is from a tie.
pub fn margin(logits: &[f32]) -> f32 {
    let top = top_k(logits, 2);
    logits[top[0]] - logits[top[1]]
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&x| (x as f64 - max).exp()).sum();
    let log_sum = sum.ln();
    logits.iter().map(|&x| x as f64 - max - log_sum).collect()
}

/// |Δlogit| statistics over every logit at every compared position, plus per-position
/// agreement of the top-1 token and of the top-5/top-10 sets.
#[derive(Default)]
pub struct LogitStats {
    pub positions: usize,
    pub values: u64,
    pub max_abs: f32,
    sum_abs: f64,
    // log2 histogram of |Δ|, 64 bins per octave from 2^-48; bin 0 holds exact zeros.
    histogram: Vec<u64>,
    pub top1_agree: usize,
    pub top5_agree: usize,
    pub top10_agree: usize,
    kl_sum: f64,
}

const BINS_PER_OCTAVE: f64 = 64.0;
const MIN_LOG2: f64 = -48.0;
const NUM_BINS: usize = 64 * 64;

fn bin(delta: f32) -> usize {
    if delta == 0.0 {
        return 0;
    }
    let index = ((delta as f64).log2() - MIN_LOG2) * BINS_PER_OCTAVE;
    (index.max(0.0) as usize + 1).min(NUM_BINS - 1)
}

fn bin_upper_edge(index: usize) -> f64 {
    if index == 0 {
        0.0
    } else {
        (MIN_LOG2 + index as f64 / BINS_PER_OCTAVE).exp2()
    }
}

impl LogitStats {
    pub fn add(&mut self, reference: &[f32], actual: &[f32]) {
        assert_eq!(reference.len(), actual.len());
        if self.histogram.is_empty() {
            self.histogram = vec![0; NUM_BINS];
        }
        for (&r, &a) in reference.iter().zip(actual) {
            assert!(r.is_finite() && a.is_finite(), "non-finite logit");
            let delta = (a - r).abs();
            self.max_abs = self.max_abs.max(delta);
            self.sum_abs += delta as f64;
            self.histogram[bin(delta)] += 1;
        }
        self.values += reference.len() as u64;
        self.positions += 1;
        let (top_r, top_a) = (top_k(reference, 10), top_k(actual, 10));
        let same_set = |k: usize| {
            let mut r = top_r[..k].to_vec();
            let mut a = top_a[..k].to_vec();
            r.sort_unstable();
            a.sort_unstable();
            r == a
        };
        self.top1_agree += usize::from(top_r[0] == top_a[0]);
        self.top5_agree += usize::from(same_set(5));
        self.top10_agree += usize::from(same_set(10));
        let (lr, la) = (log_softmax(reference), log_softmax(actual));
        self.kl_sum += lr
            .iter()
            .zip(&la)
            .map(|(r, a)| r.exp() * (r - a))
            .sum::<f64>();
    }

    pub fn merge(&mut self, other: &LogitStats) {
        if self.histogram.is_empty() {
            self.histogram = vec![0; NUM_BINS];
        }
        self.positions += other.positions;
        self.values += other.values;
        self.max_abs = self.max_abs.max(other.max_abs);
        self.sum_abs += other.sum_abs;
        for (mine, theirs) in self.histogram.iter_mut().zip(&other.histogram) {
            *mine += theirs;
        }
        self.top1_agree += other.top1_agree;
        self.top5_agree += other.top5_agree;
        self.top10_agree += other.top10_agree;
        self.kl_sum += other.kl_sum;
    }

    pub fn mean_abs(&self) -> f64 {
        self.sum_abs / self.values as f64
    }

    /// Upper edge of the histogram bin holding the 99th percentile (≤ 1.1% above it).
    pub fn p99_abs(&self) -> f64 {
        self.quantile_abs(0.99)
    }

    /// Upper edge of the histogram bin holding quantile q of |Δ| (≤ 1.1% above it).
    pub fn quantile_abs(&self, q: f64) -> f64 {
        let target = (self.values as f64 * q).ceil() as u64;
        let mut seen = 0;
        for (index, count) in self.histogram.iter().enumerate() {
            seen += count;
            if seen >= target {
                return bin_upper_edge(index);
            }
        }
        self.max_abs as f64
    }

    pub fn mean_kl(&self) -> f64 {
        self.kl_sum / self.positions as f64
    }

    pub fn row(&self, label: &str) -> String {
        format!(
            "| {label} | {:.3e} | {:.3e} | {:.3e} | {}/{} | {}/{} | {}/{} | {:.3e} |",
            self.max_abs,
            self.p99_abs(),
            self.mean_abs(),
            self.top1_agree,
            self.positions,
            self.top5_agree,
            self.positions,
            self.top10_agree,
            self.positions,
            self.mean_kl(),
        )
    }

    pub fn quantile_row(&self, label: &str) -> String {
        format!(
            "| {label} | {:.3e} | {:.3e} | {:.3e} | {:.3e} | {:.3e} | {:.3e} |",
            self.quantile_abs(0.5),
            self.quantile_abs(0.9),
            self.quantile_abs(0.99),
            self.quantile_abs(0.999),
            self.quantile_abs(0.99999),
            self.max_abs,
        )
    }

    pub const QUANTILE_HEADER: &'static str = "| prompt | p50 abs | p90 abs | p99 abs | p99.9 abs | p99.999 abs | max abs |\n|---|---|---|---|---|---|---|";

    pub const HEADER: &'static str = "| prompt | max abs | p99 abs | mean abs | top-1 | top-5 set | top-10 set | mean KL |\n|---|---|---|---|---|---|---|---|";
}
