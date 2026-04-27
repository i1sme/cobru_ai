use crate::matrix::Matrix;
use crate::network::{Network, Activation, ForwardCache};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Loss {
    /// Mean squared error — averaged over both batch and output dimension.
    Mse,
    /// Categorical cross-entropy — averaged over batch only. Requires the
    /// last layer activation to be `Softmax`; in this combination the
    /// gradient w.r.t. last-layer pre-activations simplifies to (pred-target)/batch.
    CrossEntropy,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Optimizer {
    /// Plain mini-batch SGD: W -= lr · g
    Sgd,
    /// Adam (Kingma & Ba 2014). State is held internally by `train`.
    Adam { beta1: f64, beta2: f64, eps: f64 },
}

impl Optimizer {
    pub fn adam_default() -> Self {
        Optimizer::Adam { beta1: 0.9, beta2: 0.999, eps: 1e-8 }
    }
}

pub struct TrainConfig {
    pub epochs: usize,
    pub lr: f64,
    pub batch_size: usize,
    pub loss: Loss,
    pub optimizer: Optimizer,
}

pub fn mse_loss(pred: &Matrix, target: &Matrix) -> f64 {
    let diff = pred.sub(target);
    diff.data.iter().map(|x| x * x).sum::<f64>() / diff.data.len() as f64
}

/// Categorical cross-entropy loss, averaged over batch (rows).
/// Assumes `pred` rows are valid probabilities (e.g. softmax outputs)
/// and `target` rows are one-hot.
pub fn cross_entropy_loss(pred: &Matrix, target: &Matrix) -> f64 {
    assert_eq!(pred.rows, target.rows);
    assert_eq!(pred.cols, target.cols);
    let mut total = 0.0f64;
    for i in 0..pred.rows {
        for j in 0..pred.cols {
            let p = pred.data[i * pred.cols + j].max(1e-12);
            let t = target.data[i * target.cols + j];
            total -= t * p.ln();
        }
    }
    total / pred.rows as f64
}

pub fn loss_value(loss: Loss, pred: &Matrix, target: &Matrix) -> f64 {
    match loss {
        Loss::Mse => mse_loss(pred, target),
        Loss::CrossEntropy => cross_entropy_loss(pred, target),
    }
}

/// Compute analytical gradients per layer via backpropagation.
/// Returns (grads_w, grads_b) with the same shapes as `net.layers[*].weights`/`.biases`.
///
/// `delta` here represents dL/dz for the layer being processed; the loop
/// transports it across the network using the layer below's activation derivative.
pub fn compute_gradients(
    net: &Network,
    cache: &ForwardCache,
    targets: &Matrix,
    loss: Loss,
) -> (Vec<Matrix>, Vec<Matrix>) {
    let n_layers = net.layers.len();
    let b = targets.rows;
    let pred = cache.acts.last().unwrap();
    let last_act = net.layers[n_layers - 1].activation;

    // Initial delta = dL/dz_last
    let mut delta = match (loss, last_act) {
        (Loss::Mse, Activation::Softmax) => {
            panic!("Loss::Mse with Softmax output is not supported (use CrossEntropy)");
        }
        (Loss::Mse, _) => {
            // dL/da_last = 2*(a - t)/N where N = b * n_out
            // dL/dz_last = dL/da_last * sigma'(z_last)
            let scale = 2.0 / (b * targets.cols) as f64;
            let d_a = pred.sub(targets).scale(scale);
            let z = &cache.zs[n_layers - 1];
            let sp = z.map(|x| last_act.deriv(x));
            d_a.mul_elem(&sp)
        }
        (Loss::CrossEntropy, Activation::Softmax) => {
            // Softmax + CE simplifies to: dL/dz_last = (pred - target) / batch
            pred.sub(targets).scale(1.0 / b as f64)
        }
        (Loss::CrossEntropy, _) => {
            panic!("Loss::CrossEntropy requires Softmax on the last layer");
        }
    };

    let mut grads_w: Vec<Matrix> = vec![Matrix::new(0, 0); n_layers];
    let mut grads_b: Vec<Matrix> = vec![Matrix::new(0, 0); n_layers];

    for l in (0..n_layers).rev() {
        let a_prev = &cache.acts[l];
        // delta is dL/dz_l => dW_l = delta^T · a_prev,  db_l = sum_rows(delta)
        grads_w[l] = delta.transpose().dot(a_prev);
        grads_b[l] = delta.sum_rows();

        if l > 0 {
            // Propagate to layer l-1: dL/da_{l-1} = delta · W_l
            let d_a_prev = delta.dot(&net.layers[l].weights);
            let z_prev = &cache.zs[l - 1];
            let act_prev = net.layers[l - 1].activation;
            // Softmax is forbidden on hidden layers (Network::new enforces this).
            let sp = z_prev.map(|x| act_prev.deriv(x));
            delta = d_a_prev.mul_elem(&sp);
        }
    }

    (grads_w, grads_b)
}

/// Verify analytical gradients (computed by backprop) against numerical
/// gradients via centred finite differences. Returns true if all relative
/// differences are within `tol`.
pub fn verify_gradients(
    net: &mut Network,
    inputs: &Matrix,
    targets: &Matrix,
    loss: Loss,
) -> bool {
    let eps: f64 = 1e-5;
    let tol: f64 = 1e-5;

    let cache = net.forward_cache(inputs);
    let (grads_w, grads_b) = compute_gradients(net, &cache, targets, loss);

    let loss_at = |net: &Network| -> f64 {
        let p = net.predict(inputs);
        loss_value(loss, &p, targets)
    };

    let mut max_diff: f64 = 0.0;
    let mut all_ok = true;
    let report_failure = |what: &str, num: f64, ana: f64, rel: f64| {
        println!("  FAIL {what}: numerical={num:.6e}  analytical={ana:.6e}  rel_diff={rel:.3e}");
    };

    let n_layers = net.layers.len();
    for l in 0..n_layers {
        let (rows, cols) = (net.layers[l].weights.rows, net.layers[l].weights.cols);
        for r in 0..rows {
            for c in 0..cols {
                let orig = net.layers[l].weights.get(r, c);
                net.layers[l].weights.set(r, c, orig + eps);
                let lp = loss_at(net);
                net.layers[l].weights.set(r, c, orig - eps);
                let lm = loss_at(net);
                net.layers[l].weights.set(r, c, orig);

                let numerical  = (lp - lm) / (2.0 * eps);
                let analytical = grads_w[l].get(r, c);
                let rel = relative_diff(numerical, analytical);
                if rel > tol {
                    all_ok = false;
                    report_failure(&format!("layer {l} W[{r},{c}]"), numerical, analytical, rel);
                }
                if rel > max_diff { max_diff = rel; }
            }
        }
        for r in 0..net.layers[l].biases.rows {
            let orig = net.layers[l].biases.data[r];
            net.layers[l].biases.data[r] = orig + eps;
            let lp = loss_at(net);
            net.layers[l].biases.data[r] = orig - eps;
            let lm = loss_at(net);
            net.layers[l].biases.data[r] = orig;

            let numerical  = (lp - lm) / (2.0 * eps);
            let analytical = grads_b[l].data[r];
            let rel = relative_diff(numerical, analytical);
            if rel > tol {
                all_ok = false;
                report_failure(&format!("layer {l} B[{r}]"), numerical, analytical, rel);
            }
            if rel > max_diff { max_diff = rel; }
        }
    }

    println!("  Max relative diff: {max_diff:.3e} (tolerance {tol:.0e})");
    all_ok
}

fn relative_diff(a: f64, b: f64) -> f64 {
    let abs = (a - b).abs();
    let denom = a.abs() + b.abs() + 1e-12;
    abs / denom
}

/// Per-parameter Adam state. Lives only inside `train()`; not serialized.
struct AdamState {
    m_w: Vec<Matrix>,
    v_w: Vec<Matrix>,
    m_b: Vec<Matrix>,
    v_b: Vec<Matrix>,
    step: i32,
}

impl AdamState {
    fn new(net: &Network) -> Self {
        let mk_zero = |rows, cols| Matrix::new(rows, cols);
        let m_w = net.layers.iter().map(|l| mk_zero(l.weights.rows, l.weights.cols)).collect();
        let v_w = net.layers.iter().map(|l| mk_zero(l.weights.rows, l.weights.cols)).collect();
        let m_b = net.layers.iter().map(|l| mk_zero(l.biases.rows, 1)).collect();
        let v_b = net.layers.iter().map(|l| mk_zero(l.biases.rows, 1)).collect();
        Self { m_w, v_w, m_b, v_b, step: 0 }
    }
}

fn adam_step(
    m: &mut Matrix, v: &mut Matrix, g: &Matrix, w: &mut Matrix,
    lr: f64, beta1: f64, beta2: f64, eps: f64, bc1: f64, bc2: f64,
) {
    debug_assert_eq!(m.data.len(), w.data.len());
    debug_assert_eq!(g.data.len(), w.data.len());
    for i in 0..w.data.len() {
        let gi = g.data[i];
        m.data[i] = beta1 * m.data[i] + (1.0 - beta1) * gi;
        v.data[i] = beta2 * v.data[i] + (1.0 - beta2) * gi * gi;
        let m_hat = m.data[i] / bc1;
        let v_hat = v.data[i] / bc2;
        w.data[i] -= lr * m_hat / (v_hat.sqrt() + eps);
    }
}

pub fn train(net: &mut Network, inputs: &Matrix, targets: &Matrix, cfg: &TrainConfig) -> Vec<f64> {
    let n_samples = inputs.rows;
    let mut epoch_losses = Vec::new();
    let mut adam = match cfg.optimizer {
        Optimizer::Adam { .. } => Some(AdamState::new(net)),
        Optimizer::Sgd         => None,
    };

    for epoch in 0..cfg.epochs {
        let mut total_loss = 0.0;
        let mut n_batches = 0;

        for batch_start in (0..n_samples).step_by(cfg.batch_size) {
            let batch_end = (batch_start + cfg.batch_size).min(n_samples);
            let x = slice_rows(inputs, batch_start, batch_end);
            let y = slice_rows(targets, batch_start, batch_end);

            let cache = net.forward_cache(&x);
            total_loss += loss_value(cfg.loss, cache.acts.last().unwrap(), &y);
            n_batches += 1;

            let (grads_w, grads_b) = compute_gradients(net, &cache, &y, cfg.loss);

            match cfg.optimizer {
                Optimizer::Sgd => {
                    for l in 0..net.layers.len() {
                        net.layers[l].weights = net.layers[l].weights.sub(&grads_w[l].scale(cfg.lr));
                        net.layers[l].biases  = net.layers[l].biases.sub(&grads_b[l].scale(cfg.lr));
                    }
                }
                Optimizer::Adam { beta1, beta2, eps } => {
                    let state = adam.as_mut().expect("Adam state should be initialised");
                    state.step += 1;
                    let bc1 = 1.0 - beta1.powi(state.step);
                    let bc2 = 1.0 - beta2.powi(state.step);
                    for l in 0..net.layers.len() {
                        adam_step(&mut state.m_w[l], &mut state.v_w[l], &grads_w[l],
                                  &mut net.layers[l].weights,
                                  cfg.lr, beta1, beta2, eps, bc1, bc2);
                        adam_step(&mut state.m_b[l], &mut state.v_b[l], &grads_b[l],
                                  &mut net.layers[l].biases,
                                  cfg.lr, beta1, beta2, eps, bc1, bc2);
                    }
                }
            }
        }

        let avg_loss = total_loss / n_batches as f64;
        epoch_losses.push(avg_loss);

        let log_every = (cfg.epochs / 20).max(1);
        if (epoch + 1) % log_every == 0 || epoch == 0 || epoch + 1 == cfg.epochs {
            println!("Epoch {:>5}/{} | Loss: {:.6}", epoch + 1, cfg.epochs, avg_loss);
        }
    }

    epoch_losses
}

/// Extract `[start, end)` rows of `m` into a new matrix.
fn slice_rows(m: &Matrix, start: usize, end: usize) -> Matrix {
    let cols = m.cols;
    let data = m.data[start * cols..end * cols].to_vec();
    Matrix::from_vec(end - start, cols, data)
}
