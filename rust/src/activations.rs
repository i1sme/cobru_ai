pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn sigmoid_deriv(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 - s)
}

/// Numerically-stable softmax over a single row.
/// Subtracts max(row) before exp to keep values in a safe range.
pub fn softmax_row(z: &[f64]) -> Vec<f64> {
    let max_z = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = z.iter().map(|&x| (x - max_z).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_eq(a: f64, b: f64, eps: f64) -> bool {
        (a - b).abs() < eps
    }

    #[test]
    fn softmax_sums_to_one() {
        let p = softmax_row(&[1.0, 2.0, 3.0, 4.0]);
        let s: f64 = p.iter().sum();
        assert!(approx_eq(s, 1.0, 1e-12), "sum = {s}");
    }

    #[test]
    fn softmax_uniform_input_uniform_output() {
        let p = softmax_row(&[2.0; 5]);
        for &v in &p {
            assert!(approx_eq(v, 0.2, 1e-12));
        }
    }

    #[test]
    fn softmax_invariant_under_constant_shift() {
        let p1 = softmax_row(&[1.0, 2.0, 3.0]);
        let p2 = softmax_row(&[101.0, 102.0, 103.0]);
        for (a, b) in p1.iter().zip(&p2) {
            assert!(approx_eq(*a, *b, 1e-12));
        }
    }

    #[test]
    fn softmax_numerically_stable_for_large_values() {
        // Without max-subtraction, exp(1000) would overflow.
        let p = softmax_row(&[1000.0, 1000.0, 1000.0]);
        for &v in &p {
            assert!(v.is_finite() && approx_eq(v, 1.0 / 3.0, 1e-12));
        }
    }

    #[test]
    fn softmax_known_values() {
        // softmax([1, 2, 3]) = exp([1,2,3]) / sum
        // = [2.7183, 7.389, 20.0855] / 30.193 ≈ [0.0900, 0.2447, 0.6652]
        let p = softmax_row(&[1.0, 2.0, 3.0]);
        assert!(approx_eq(p[0], 0.0900305732, 1e-8));
        assert!(approx_eq(p[1], 0.2447284711, 1e-8));
        assert!(approx_eq(p[2], 0.6652409558, 1e-8));
    }
}
