use rand::Rng;
use crate::matrix::Matrix;
use crate::activations::{sigmoid, sigmoid_deriv, softmax_row};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Activation {
    Sigmoid,
    /// Row-wise softmax. Allowed only on the last layer (paired with
    /// `Loss::CrossEntropy` for a numerically clean gradient). Hidden
    /// layers must not use this — `forward_full` enforces the rule.
    Softmax,
}

impl Activation {
    /// Element-wise application. Panics for `Softmax` because softmax
    /// is row-wise; the forward path special-cases it instead.
    pub fn apply(&self, x: f64) -> f64 {
        match self {
            Activation::Sigmoid => sigmoid(x),
            Activation::Softmax => panic!("Softmax is row-wise; use Network::forward_full"),
        }
    }
    pub fn deriv(&self, x: f64) -> f64 {
        match self {
            Activation::Sigmoid => sigmoid_deriv(x),
            Activation::Softmax => panic!(
                "Softmax derivative is computed via the (pred - target)/N \
                 simplification when paired with cross-entropy loss"
            ),
        }
    }
}

pub struct Layer {
    pub weights: Matrix, // shape: [out x in]
    pub biases: Matrix,  // shape: [out x 1]
    pub activation: Activation,
}

pub struct Network {
    pub layers: Vec<Layer>,
}

impl Network {
    pub fn new(sizes: &[usize], activations: &[Activation]) -> Self {
        assert_eq!(sizes.len() - 1, activations.len());
        // Softmax may only appear on the last layer.
        for (i, &a) in activations.iter().enumerate() {
            if matches!(a, Activation::Softmax) {
                assert_eq!(
                    i, activations.len() - 1,
                    "Softmax may only appear on the last layer (got it at layer {i})"
                );
            }
        }
        let mut rng = rand::thread_rng();
        let layers = sizes.windows(2).zip(activations.iter()).map(|(pair, &act)| {
            let (n_in, n_out) = (pair[0], pair[1]);
            let limit = (6.0_f64 / (n_in + n_out) as f64).sqrt();
            let w_data: Vec<f64> = (0..n_out * n_in).map(|_| rng.gen_range(-limit..limit)).collect();
            Layer {
                weights: Matrix::from_vec(n_out, n_in, w_data),
                biases: Matrix::new(n_out, 1),
                activation: act,
            }
        }).collect();
        Network { layers }
    }

    /// Returns (pre-activations, activations) per layer; activations[0] = input.
    /// For Softmax, applies the function row-wise instead of element-wise.
    ///
    /// Uses `dot_xt(weights)` instead of `dot(weights.transpose())` to avoid
    /// materialising a transpose every forward pass and to keep the inner
    /// loop's memory access contiguous (auto-vectorisation friendly).
    pub fn forward_full(&self, input: &Matrix) -> (Vec<Matrix>, Vec<Matrix>) {
        let mut a = input.clone();
        let mut zs = Vec::new();
        let mut acts = vec![a.clone()];
        for layer in &self.layers {
            // a:       [batch × n_in]
            // weights: [n_out × n_in]
            // z = a · weights^T  =>  [batch × n_out]
            let z = a.dot_xt(&layer.weights).add_bias(&layer.biases);
            let a_next = match layer.activation {
                Activation::Softmax => apply_softmax_rowwise(&z),
                other => z.map(|x| other.apply(x)),
            };
            zs.push(z);
            acts.push(a_next.clone());
            a = a_next;
        }
        (zs, acts)
    }

    pub fn predict(&self, input: &Matrix) -> Matrix {
        let (_, acts) = self.forward_full(input);
        acts.into_iter().last().unwrap()
    }

    pub fn forward_cache(&self, input: &Matrix) -> ForwardCache {
        let (zs, acts) = self.forward_full(input);
        ForwardCache { zs, acts }
    }
}

fn apply_softmax_rowwise(z: &Matrix) -> Matrix {
    let mut out = vec![0.0f64; z.rows * z.cols];
    for r in 0..z.rows {
        let row = &z.data[r * z.cols..(r + 1) * z.cols];
        let p = softmax_row(row);
        out[r * z.cols..(r + 1) * z.cols].copy_from_slice(&p);
    }
    Matrix::from_vec(z.rows, z.cols, out)
}

pub struct ForwardCache {
    pub zs: Vec<Matrix>,
    pub acts: Vec<Matrix>,
}
