use crate::model::{DecodeCache, Model};
use crate::output_head::LogitRows;
use rayon::prelude::*;
use std::io;
use std::sync::Arc;

/// Candidate positions allocated up front on Metal; a longer candidate recomputes
/// the prompt once to grow the cache.
const METAL_HEADROOM: usize = 64;

/// A cached prompt bound to its model, reusable for scoring independent continuations.
///
/// Prompt and candidate text are not normalized or trimmed, and are tokenized separately.
/// Bytes the vocabulary cannot represent are ignored by the tokenizer (for zenz,
/// ASCII space and newline).
/// No separator or chat template is added. Each score includes the candidate's tokens
/// followed by the tokenizer's end token.
///
/// ```no_run
/// # use std::{io, path::Path, sync::Arc};
/// # use pyxis::model::Model;
/// # fn main() -> io::Result<()> {
/// let model = Arc::new(Model::load(Path::new("model.gguf"), None, false)?);
/// let mut prompt = model.prompt("日本の首都は")?;
/// let scores = prompt.score(&["東京", "京都"])?;
/// # Ok(())
/// # }
/// ```
pub struct Prompt {
    model: Arc<Model>,
    tokens: Vec<u32>,
    cache: DecodeCache,
    logits: Vec<f32>,
}

impl Prompt {
    pub(crate) fn new(model: Arc<Model>, text: &str) -> io::Result<Self> {
        let tokens = encode(&model, text, "prompt")?;
        if model
            .context_length()
            .is_some_and(|limit| tokens.len() > limit)
        {
            return Err(invalid_input("prompt exceeds context length"));
        }
        let (cache, logits) = model.prefill(&tokens, METAL_HEADROOM)?;
        Ok(Self {
            model,
            tokens,
            cache,
            logits,
        })
    }

    /// Returns summed log-probabilities, including the end token, in input order.
    /// An empty list returns an empty vector. Empty text, text with no tokens, and
    /// prompt-plus-candidate sequences exceeding the context length are `InvalidInput`.
    /// All candidates are validated before inference; one invalid candidate fails
    /// the whole call. The cached prompt is preserved on both success and error.
    /// A GPU failure returns an error of kind [`io::ErrorKind::Other`].
    /// Nothing is printed.
    pub fn score(&mut self, candidates: &[&str]) -> io::Result<Vec<f64>> {
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        let candidates: Vec<_> = candidates
            .iter()
            .enumerate()
            .map(|(index, text)| {
                let label = format!("candidate {index}");
                let tokens = encode(&self.model, text, &label)?;
                if self
                    .model
                    .context_length()
                    .is_some_and(|limit| self.tokens.len() + tokens.len() > limit)
                {
                    return Err(invalid_input(format!("{label} exceeds context length")));
                }
                Ok(tokens)
            })
            .collect::<io::Result<_>>()?;

        // Grow once for the longest candidate; keep the old prompt if prefill fails.
        let longest = candidates.iter().map(Vec::len).max().unwrap();
        if self
            .cache
            .capacity()
            .is_some_and(|capacity| self.tokens.len() + longest > capacity)
        {
            (self.cache, self.logits) = self.model.prefill(&self.tokens, longest)?;
        }
        let vocab_size = self.logits.len();
        let eos = self.model.tokenizer().eos_token_id();
        let mut scores = Vec::with_capacity(candidates.len());
        for tokens in candidates {
            // ponytail: All logit rows of a candidate are held at once (about 0.6 MB
            // per token for Qwen3). Run the output head in chunks if candidates of
            // thousands of tokens are ever needed.
            let logits = self.model.forward_tokens(
                &tokens,
                self.tokens.len(),
                &mut self.cache,
                LogitRows::All,
            );
            self.cache.truncate(self.tokens.len());
            let logits = logits?;

            // Each vocabulary reduction is independent; sum the results in token order.
            let probabilities: Vec<f64> = (0..=tokens.len())
                .into_par_iter()
                .map(|position| {
                    let row = if position == 0 {
                        &self.logits
                    } else {
                        &logits[(position - 1) * vocab_size..position * vocab_size]
                    };
                    log_probability(row, tokens.get(position).copied().unwrap_or(eos))
                })
                .collect();
            scores.push(probabilities.into_iter().sum());
        }
        Ok(scores)
    }
}

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn encode(model: &Model, text: &str, label: &str) -> io::Result<Vec<u32>> {
    if text.is_empty() {
        return Err(invalid_input(format!("{label} is empty")));
    }
    let tokens = model
        .tokenizer()
        .try_encode(text)
        .map_err(|_| invalid_input(format!("{label} could not be tokenized")))?;
    if tokens.is_empty() {
        return Err(invalid_input(format!("{label} produces no tokens")));
    }
    Ok(tokens)
}

fn log_probability(logits: &[f32], token: u32) -> f64 {
    let max = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    f64::from(logits[token as usize]) - max - sum.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_probability_is_stable_for_large_and_small_logits() {
        for value in [1000.0, -1000.0, f32::MAX, f32::MIN] {
            assert!((log_probability(&[value, value], 1) + 2.0_f64.ln()).abs() < 1e-12);
        }
        assert_eq!(log_probability(&[1000.0, -1000.0], 1), -2000.0);
        assert_eq!(log_probability(&[-1000.0], 0), 0.0);
    }
}
