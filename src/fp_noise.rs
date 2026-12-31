//! Rounding-level noise injection, used only to measure the model's fp-noise envelope.
//!
//! When enabled, every op output on the CPU path (matmul, normalization, RoPE, attention
//! scores/probabilities/outputs, activations, bias/position adds, residual add) moves by
//! exactly one ulp, up or down, chosen by a seeded hash. Disabled (the default), `perturb`
//! returns after one atomic load and
//! the arithmetic is untouched. The state is process-global: enable it only in a test binary
//! that runs nothing else concurrently.

use std::sync::atomic::{AtomicU64, Ordering};

static SEED: AtomicU64 = AtomicU64::new(0);
static CALL: AtomicU64 = AtomicU64::new(0);

/// Enables noise with a non-zero seed and restarts the call counter, so a run is reproducible.
pub fn enable(seed: u64) {
    assert_ne!(seed, 0, "seed 0 means disabled");
    CALL.store(0, Ordering::SeqCst);
    SEED.store(seed, Ordering::SeqCst);
}

pub fn disable() {
    SEED.store(0, Ordering::SeqCst);
}

/// Moves each value one ulp up or down. Ops call this in a fixed sequential order, so the
/// call counter and element index identify each value independently of rayon scheduling.
pub(crate) fn perturb(values: &mut [f32]) {
    let seed = SEED.load(Ordering::Relaxed);
    if seed == 0 {
        return;
    }
    let call = CALL.fetch_add(1, Ordering::Relaxed);
    perturb_with(seed, call, values);
}

fn perturb_with(seed: u64, call: u64, values: &mut [f32]) {
    for (index, value) in values.iter_mut().enumerate() {
        if !value.is_finite() {
            continue;
        }
        let hash = splitmix64(seed ^ splitmix64(call ^ splitmix64(index as u64)));
        *value = if hash & 1 == 0 {
            value.next_up()
        } else {
            value.next_down()
        };
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Lib tests share one process, so these tests never enable the global noise.
    #[test]
    fn disabled_perturb_leaves_values_unchanged() {
        let original = vec![1.0_f32, -2.5, 0.0];
        let mut values = original.clone();
        perturb(&mut values);
        assert_eq!(values, original);
    }

    #[test]
    fn perturb_with_moves_finite_values_by_one_ulp_reproducibly() {
        let original = vec![1.0_f32, -2.5, 0.0, 1e-30, f32::NEG_INFINITY, 3.0, 4.0, 5.0];
        let mut values = original.clone();
        perturb_with(7, 3, &mut values);
        for (&new, &old) in values.iter().zip(&original) {
            if old.is_finite() {
                assert!(new == old.next_up() || new == old.next_down());
            } else {
                assert_eq!(new, old);
            }
        }
        assert!(values.iter().zip(&original).any(|(n, o)| n > o));
        assert!(values.iter().zip(&original).any(|(n, o)| n < o));

        let mut again = original.clone();
        perturb_with(7, 3, &mut again);
        assert_eq!(again, values);
    }
}
