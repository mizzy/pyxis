use crate::output_head::argmax;
use std::sync::atomic::{AtomicU64, Ordering};

const DEFAULT_RNG_SEED: u64 = 42;

pub struct Sampler {
    temperature: f32,
    top_p: f32,
    repetition_penalty: f32,
    rng_state: AtomicU64,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, repetition_penalty: f32) -> Self {
        Self {
            temperature,
            top_p,
            repetition_penalty,
            rng_state: AtomicU64::new(DEFAULT_RNG_SEED),
        }
    }

    pub fn sample(&self, logits: &mut [f32], token_ids: &[u32]) -> usize {
        self.apply_repetition_penalty(logits, token_ids);

        if self.temperature == 0.0 {
            return argmax(logits);
        }

        self.apply_temperature(logits);
        self.apply_top_p_and_sample(logits)
    }

    fn apply_temperature(&self, logits: &mut [f32]) {
        let temperature = self.temperature;
        for logit in logits {
            *logit /= temperature;
        }
    }

    fn apply_top_p_and_sample(&self, logits: &mut [f32]) -> usize {
        assert!(!logits.is_empty());

        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = Vec::with_capacity(logits.len());
        let mut sum = 0.0_f32;
        // Keep the f32 sum in index order to preserve seeded sampling.
        for &logit in logits.iter() {
            let prob = (logit - max).exp();
            probs.push(prob);
            sum += prob;
        }

        // Tokens below this probability hold under (1 - top_p) / 2 of the mass together, so
        // the prefix normally lies among the tokens at or above it. Those are exactly the
        // top of the full order, so their sorted prefix is the full sorted prefix. If they
        // do not reach top_p (or NaN/odd top_p values), fall back to the whole vocabulary.
        let threshold = (1.0 - self.top_p) / (2.0 * probs.len() as f32);
        if sum.is_finite() && threshold > 0.0 {
            let mut candidates = Vec::new();
            for (idx, prob) in probs.iter_mut().enumerate() {
                *prob /= sum;
                if *prob >= threshold {
                    candidates.push((idx, *prob));
                }
            }
            if let Some(cutoff_idx) = self.sort_top_p_prefix(&mut candidates) {
                return self.sample_from(&candidates[..cutoff_idx]);
            }
        } else {
            for prob in &mut probs {
                *prob /= sum;
            }
        }
        let mut probs = probs.into_iter().enumerate().collect::<Vec<_>>();
        let cutoff_idx = self.sort_top_p_prefix(&mut probs).unwrap_or(probs.len());
        self.sample_from(&probs[..cutoff_idx])
    }

    /// Sorts the smallest prefix (by descending probability, ties by index) whose
    /// cumulative sum reaches top_p and returns its length; None, with everything sorted,
    /// if the whole slice does not reach it.
    fn sort_top_p_prefix(&self, probs: &mut [(usize, f32)]) -> Option<usize> {
        // Index order preserves ties from the original stable probability sort.
        let compare = |a: &(usize, f32), b: &(usize, f32)| {
            b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0))
        };
        let mut k = 64.min(probs.len());
        loop {
            if k < probs.len() {
                probs.select_nth_unstable_by(k, compare);
            }
            probs[..k].sort_unstable_by(compare);

            // Restart the sum to preserve the original addition order.
            let mut cumulative = 0.0;
            for (idx, (_, prob)) in probs[..k].iter().enumerate() {
                cumulative += prob;
                if cumulative >= self.top_p {
                    return Some(idx + 1);
                }
            }
            if k == probs.len() {
                return None;
            }
            k = (k * 2).min(probs.len());
        }
    }

    fn sample_from(&self, filtered: &[(usize, f32)]) -> usize {
        let filtered_sum = filtered.iter().map(|(_, prob)| prob).sum::<f32>();
        let threshold = self.next_random_f32() * filtered_sum;

        let mut acc = 0.0;
        for &(token_idx, prob) in filtered {
            acc += prob;
            if acc >= threshold {
                return token_idx;
            }
        }

        filtered.last().unwrap().0
    }

    fn next_random_f32(&self) -> f32 {
        let next = xorshift64(self.rng_state.load(Ordering::Relaxed));
        self.rng_state.store(next, Ordering::Relaxed);
        (next as f32) / (u64::MAX as f32)
    }

    fn apply_repetition_penalty(&self, logits: &mut [f32], token_ids: &[u32]) {
        if self.repetition_penalty == 1.0 {
            return;
        }

        for token_id in token_ids {
            let idx = *token_id as usize;
            if idx < logits.len() {
                if logits[idx] > 0.0 {
                    logits[idx] /= self.repetition_penalty;
                } else {
                    logits[idx] *= self.repetition_penalty;
                }
            }
        }
    }
}

fn xorshift64(mut state: u64) -> u64 {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    state
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Sampler {
        fn reference_apply_top_p_and_sample(&self, logits: &mut [f32]) -> usize {
            assert!(!logits.is_empty());

            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs = logits
                .iter()
                .enumerate()
                .map(|(idx, &logit)| (idx, (logit - max).exp()))
                .collect::<Vec<_>>();
            let sum = probs.iter().map(|(_, prob)| prob).sum::<f32>();

            for (_, prob) in &mut probs {
                *prob /= sum;
            }

            probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

            let mut cumulative = 0.0;
            let mut cutoff_idx = probs.len();
            for (idx, (_, prob)) in probs.iter().enumerate() {
                cumulative += prob;
                if cumulative >= self.top_p {
                    cutoff_idx = idx + 1;
                    break;
                }
            }

            let filtered = &probs[..cutoff_idx];
            let filtered_sum = filtered.iter().map(|(_, prob)| prob).sum::<f32>();
            let threshold = self.next_random_f32() * filtered_sum;

            let mut acc = 0.0;
            for &(token_idx, prob) in filtered {
                acc += prob;
                if acc >= threshold {
                    return token_idx;
                }
            }

            filtered.last().unwrap().0
        }
    }

    fn assert_matches_reference(logits: &[f32], top_p: f32, seed: u64) {
        let sampler = Sampler::new(1.0, top_p, 1.0);
        let reference = Sampler::new(1.0, top_p, 1.0);
        sampler.rng_state.store(seed, Ordering::Relaxed);
        reference.rng_state.store(seed, Ordering::Relaxed);
        let mut actual_logits = logits.to_vec();
        let mut reference_logits = logits.to_vec();

        for draw in 0..20 {
            assert_eq!(
                sampler.apply_top_p_and_sample(&mut actual_logits),
                reference.reference_apply_top_p_and_sample(&mut reference_logits),
                "len={}, top_p={top_p}, seed={seed}, draw={draw}",
                logits.len()
            );
            assert_eq!(
                sampler.rng_state.load(Ordering::Relaxed),
                reference.rng_state.load(Ordering::Relaxed)
            );
        }
    }

    #[test]
    fn seeded_rng_keeps_its_recorded_sequence() {
        let sampler = Sampler::new(1.0, 1.0, 1.0);
        for state in [
            45_454_805_674,
            11_532_217_803_599_905_471,
            10_021_416_941_527_320_954,
            2_899_061_411_254_629_736,
            5_661_411_637_479_084_162,
            10_094_803_945_545_275_427,
        ] {
            assert_eq!(sampler.next_random_f32(), state as f32 / u64::MAX as f32);
            assert_eq!(sampler.rng_state.load(Ordering::Relaxed), state);
        }
    }

    #[test]
    fn no_penalty_leaves_logits_unchanged() {
        let sampler = Sampler::new(0.0, 1.0, 1.0);
        let mut logits = vec![1.0, 3.0, 2.0];

        sampler.apply_repetition_penalty(&mut logits, &[1]);

        assert_eq!(logits, vec![1.0, 3.0, 2.0]);
    }

    #[test]
    fn penalty_reduces_positive_logits() {
        let sampler = Sampler::new(0.0, 1.0, 1.5);
        let mut logits = vec![1.0, 3.0, 2.0];

        sampler.apply_repetition_penalty(&mut logits, &[1]);

        assert_eq!(logits, vec![1.0, 2.0, 2.0]);
    }

    #[test]
    fn penalty_amplifies_negative_logits() {
        let sampler = Sampler::new(0.0, 1.0, 1.5);
        let mut logits = vec![-3.0, 1.0, 2.0];

        sampler.apply_repetition_penalty(&mut logits, &[0]);

        assert_eq!(logits, vec![-4.5, 1.0, 2.0]);
    }

    #[test]
    fn sample_returns_different_token_when_repeated() {
        let sampler = Sampler::new(0.0, 1.0, 2.0);
        let mut logits = vec![2.0, 3.0, 1.0];

        let token_id = sampler.sample(&mut logits, &[1]);

        assert_eq!(token_id, 0);
    }

    #[test]
    fn penalty_handles_duplicate_token_ids() {
        let sampler = Sampler::new(0.0, 1.0, 1.5);
        let mut logits = vec![1.0, 9.0, 2.0];

        sampler.apply_repetition_penalty(&mut logits, &[1, 1]);

        assert_eq!(logits, vec![1.0, 4.0, 2.0]);
    }

    #[test]
    fn temperature_zero_returns_argmax() {
        let sampler = Sampler::new(0.0, 1.0, 1.0);
        let mut logits = vec![1.0, 4.0, 2.0];

        let token_id = sampler.sample(&mut logits, &[]);

        assert_eq!(token_id, 1);
    }

    #[test]
    fn apply_temperature_scales_logits() {
        let sampler = Sampler::new(2.0, 1.0, 1.0);
        let mut logits = vec![2.0, 4.0];

        sampler.apply_temperature(&mut logits);

        assert_eq!(logits, vec![1.0, 2.0]);
    }

    #[test]
    fn top_p_one_samples_from_all() {
        let sampler = Sampler::new(1.0, 1.0, 1.0);
        let mut seen = [false; 3];

        for _ in 0..20 {
            let mut logits = vec![0.0, 0.0, 0.0];
            let token_id = sampler.sample(&mut logits, &[]);
            seen[token_id] = true;
        }

        assert_eq!(seen, [true, true, true]);
    }

    #[test]
    fn top_p_filters_low_probability_tokens() {
        let sampler = Sampler::new(1.0, 0.9, 1.0);

        for _ in 0..20 {
            let mut logits = vec![10.0, 0.0, 0.0];
            let token_id = sampler.sample(&mut logits, &[]);

            assert_eq!(token_id, 0);
        }
    }

    #[test]
    fn sample_with_temperature_and_top_p() {
        let sampler = Sampler::new(0.7, 0.9, 1.2);
        let mut logits = vec![1.0, 3.0, 2.0];

        let token_id = sampler.sample(&mut logits, &[1]);

        assert!(token_id < logits.len());
    }

    #[test]
    fn non_unit_temperature_matches_stable_sort() {
        let mut state = 123456789_u64;
        let logits = (0..151936)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let uniform = (state >> 40) as f32 / (1_u32 << 24) as f32;
                (2.0 * uniform - 1.0) * 8.0
            })
            .collect::<Vec<_>>();

        for temperature in [0.1, 0.7, 2.0] {
            for top_p in [0.0, 0.9, 1.0] {
                for seed in [0, 1, DEFAULT_RNG_SEED, u64::MAX] {
                    let sampler = Sampler::new(temperature, top_p, 1.0);
                    let reference = Sampler::new(temperature, top_p, 1.0);
                    sampler.rng_state.store(seed, Ordering::Relaxed);
                    reference.rng_state.store(seed, Ordering::Relaxed);

                    for draw in 0..5 {
                        let mut actual_logits = logits.clone();
                        let mut reference_logits = logits.clone();
                        for logit in &mut reference_logits {
                            *logit /= temperature;
                        }

                        assert_eq!(
                            sampler.sample(&mut actual_logits, &[]),
                            reference.reference_apply_top_p_and_sample(&mut reference_logits),
                            "temperature={temperature}, top_p={top_p}, seed={seed}, draw={draw}"
                        );
                        assert_eq!(actual_logits, reference_logits);
                        assert_eq!(
                            sampler.rng_state.load(Ordering::Relaxed),
                            reference.rng_state.load(Ordering::Relaxed)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn top_p_matches_stable_sort_for_random_logits() {
        let mut state = 123456789_u64;
        for len in [1, 2, 7, 1000, 151936] {
            for case in 0..8 {
                let scale = [1.0, 8.0, 32.0, 128.0][case % 4];
                let logits = (0..len)
                    .map(|_| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let uniform = (state >> 40) as f32 / (1_u32 << 24) as f32;
                        (2.0 * uniform - 1.0) * scale
                    })
                    .collect::<Vec<_>>();

                for top_p in [0.0, 0.1, 0.5, 0.9, 0.999, 1.0] {
                    assert_matches_reference(&logits, top_p, case as u64 + 1);
                }
            }
        }
    }

    #[test]
    fn top_p_matches_stable_sort_with_ties() {
        for len in [1, 2, 7, 63, 64, 65, 127, 128, 129, 1000, 151936] {
            let all_equal = vec![0.0; len];
            let quantized = (0..len)
                .map(|idx| (idx * 37 % 5) as f32 - 2.0)
                .collect::<Vec<_>>();
            let sparse = (0..len)
                .map(|idx| if idx % 71 == 0 { 0.0 } else { -128.0 })
                .collect::<Vec<_>>();

            for logits in [&all_equal, &quantized, &sparse] {
                for top_p in [0.0, 0.1, 0.5, 0.9, 0.999, 1.0] {
                    assert_matches_reference(logits, top_p, DEFAULT_RNG_SEED);
                }
            }
        }
    }

    #[test]
    fn top_p_one_matches_stable_sort_when_cumulative_rounds_below_one() {
        let logits = vec![0.0; 1000];
        let prob = 1.0 / logits.len() as f32;
        let cumulative = logits.iter().fold(0.0_f32, |acc, _| acc + prob);
        assert!(cumulative < 1.0);

        assert_matches_reference(&logits, 1.0, DEFAULT_RNG_SEED);
    }

    #[test]
    fn top_p_matches_stable_sort_for_extreme_values_and_rng_states() {
        for logits in [
            vec![f32::MIN, 0.0, f32::MAX, f32::NEG_INFINITY],
            vec![f32::MAX, f32::MAX, f32::MIN, f32::NEG_INFINITY],
            vec![0.0, -104.0, f32::NEG_INFINITY],
            vec![-0.0, 0.0, -0.0, 0.0],
        ] {
            for top_p in [
                f32::NEG_INFINITY,
                -1.0,
                0.0,
                0.1,
                0.5,
                0.9,
                0.999,
                1.0,
                1.1,
                f32::INFINITY,
                f32::NAN,
            ] {
                for seed in [0, 1, DEFAULT_RNG_SEED, u64::MAX] {
                    assert_matches_reference(&logits, top_p, seed);
                }
            }
        }
    }

    #[test]
    fn top_p_preserves_nan_and_empty_input_behavior() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let mut nan_at_end = vec![0.0; 65];
        nan_at_end[64] = f32::NAN;
        for mut logits in [
            vec![],
            vec![f32::NAN],
            vec![f32::INFINITY],
            vec![f32::NEG_INFINITY],
            vec![f32::NAN, 0.0],
            vec![f32::INFINITY, 0.0],
            vec![f32::NEG_INFINITY; 2],
            nan_at_end,
        ] {
            let sampler = Sampler::new(1.0, 1.0, 1.0);
            let reference = Sampler::new(1.0, 1.0, 1.0);
            let mut reference_logits = logits.clone();
            let actual = catch_unwind(AssertUnwindSafe(|| {
                sampler.apply_top_p_and_sample(&mut logits)
            }));
            let expected = catch_unwind(AssertUnwindSafe(|| {
                reference.reference_apply_top_p_and_sample(&mut reference_logits)
            }));

            assert_eq!(actual.ok(), expected.ok(), "logits={logits:?}");
            assert_eq!(
                sampler.rng_state.load(Ordering::Relaxed),
                reference.rng_state.load(Ordering::Relaxed)
            );
        }
    }
}
