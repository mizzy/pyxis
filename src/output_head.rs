use crate::matmul::matmul;
use crate::weights::Weights;

#[derive(Clone, Copy)]
pub(crate) enum LogitRows {
    Last,
    All,
}

pub struct OutputHead {
    weight: Weights,
    vocab_size: usize,
    hidden_dim: usize,
}

impl OutputHead {
    pub fn new(weight: Weights, vocab_size: usize, hidden_dim: usize) -> Self {
        assert_eq!(weight.len(), vocab_size * hidden_dim);

        Self {
            weight,
            vocab_size,
            hidden_dim,
        }
    }

    pub fn logits(&self, hidden_state: &[f32]) -> Vec<f32> {
        assert_eq!(hidden_state.len(), self.hidden_dim);
        self.logits_for_rows(hidden_state)
    }

    pub(crate) fn logits_for_rows(&self, hidden_state: &[f32]) -> Vec<f32> {
        matmul(hidden_state, &self.weight, self.vocab_size, self.hidden_dim)
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn metal_parts(&self) -> (&Weights, usize, usize) {
        (&self.weight, self.vocab_size, self.hidden_dim)
    }

    pub fn greedy(&self, hidden_state: &[f32]) -> usize {
        argmax(&self.logits(hidden_state))
    }
}

pub fn argmax(values: &[f32]) -> usize {
    assert!(!values.is_empty());

    let mut max_idx = 0;
    let mut max_value = values[0];

    for (idx, value) in values.iter().copied().enumerate().skip(1) {
        if value > max_value {
            max_idx = idx;
            max_value = value;
        }
    }

    max_idx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logits_with_identity_weight() {
        let output_head = OutputHead::new(
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0].into(),
            3,
            3,
        );

        let logits = output_head.logits(&[1.0, 2.0, 3.0]);

        assert_eq!(logits, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn logits_returns_correct_length() {
        let output_head = OutputHead::new(vec![0.0; 12].into(), 4, 3);

        let logits = output_head.logits(&[1.0, 2.0, 3.0]);

        assert_eq!(logits.len(), 4);
    }

    #[test]
    fn logits_for_rows_matches_individual_rows() {
        let head = OutputHead::new(vec![1.0, 0.5, -1.0, 2.0, 1.0, 0.0].into(), 3, 2);
        let hidden = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0];
        let expected: Vec<_> = hidden
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|row| head.logits(row))
            .collect();
        assert_eq!(head.logits_for_rows(&hidden), expected);
    }

    #[test]
    #[should_panic]
    fn logits_panics_on_multi_row_hidden_state() {
        let output_head = OutputHead::new(vec![0.0; 12].into(), 4, 3);

        output_head.logits(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn greedy_returns_argmax_of_logits() {
        let output_head = OutputHead::new(vec![1.0, 0.0, 3.0, 0.0, 2.0, 0.0].into(), 3, 2);

        let token_id = output_head.greedy(&[1.0, 1.0]);

        assert_eq!(token_id, 1);
    }

    #[test]
    fn argmax_returns_index_of_largest() {
        assert_eq!(argmax(&[1.0, 3.0, 2.0]), 1);
    }

    #[test]
    fn argmax_handles_negative_values() {
        assert_eq!(argmax(&[-3.0, -1.0, -2.0]), 1);
    }

    #[test]
    #[should_panic]
    fn new_panics_on_wrong_weight_length() {
        OutputHead::new(vec![0.0; 10].into(), 3, 4);
    }
}
