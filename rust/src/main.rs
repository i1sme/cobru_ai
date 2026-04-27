mod matrix;
mod activations;
mod network;
mod train;
mod io;

use std::env;
use matrix::Matrix;
use network::{Network, Activation};
use train::{TrainConfig, train, verify_gradients, Loss, Optimizer};
use io::{write_processed_data, read_processed_data, write_weights, write_training_log, load_mnist};

fn main() {
    let args: Vec<String> = env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("train");

    match cmd {
        "generate"   => cmd_generate(),
        "train"      => {
            // Optional extra args = hidden layer sizes. Default: [4].
            let hidden: Vec<usize> = args.iter().skip(2)
                .map(|s| s.parse().expect("hidden layer size must be integer"))
                .collect();
            let hidden = if hidden.is_empty() { vec![4] } else { hidden };
            cmd_train(&hidden);
        }
        "check-grad"    => cmd_check_grad(),
        "prepare-mnist" => {
            let limit: usize = args.get(2).map(|s| s.parse().expect("subset size must be a non-negative integer")).unwrap_or(0);
            cmd_prepare_mnist(limit);
        }
        "train-mnist"   => {
            // train-mnist [epochs] [hidden_size]
            let epochs:      usize = args.get(2).map(|s| s.parse().expect("epochs must be integer")).unwrap_or(20);
            let hidden_size: usize = args.get(3).map(|s| s.parse().expect("hidden size must be integer")).unwrap_or(128);
            cmd_train_mnist(epochs, hidden_size);
        }
        _ => {
            eprintln!("Usage: cobru_ai [generate | train [hidden_sizes...] | check-grad | prepare-mnist [N] | train-mnist [epochs] [hidden]]");
            std::process::exit(1);
        }
    }
}

/// Train an MNIST classifier (sigmoid hidden + softmax output, cross-entropy loss, Adam).
/// Reads `data/processed_train.bin` and `data/processed_test.bin` (must be prepared first).
fn cmd_train_mnist(epochs: usize, hidden_size: usize) {
    let train_path   = "../data/processed_train.bin";
    let test_path    = "../data/processed_test.bin";
    let weights_path = "../data/weights.bin";
    let log_path     = "../logs/training_log.txt";

    println!("Reading {} ...", train_path);
    let (train_x, train_y) = read_processed_data(train_path);
    println!("Reading {} ...", test_path);
    let (test_x, test_y)   = read_processed_data(test_path);
    println!("Train: {} samples, Test: {} samples ({} inputs, {} classes)",
             train_x.rows, test_x.rows, train_x.cols, train_y.cols);

    let mut net = Network::new(
        &[train_x.cols, hidden_size, train_y.cols],
        &[Activation::Sigmoid, Activation::Softmax],
    );

    let cfg = TrainConfig {
        epochs,
        lr: 0.001,
        batch_size: 64,
        loss: Loss::CrossEntropy,
        optimizer: Optimizer::adam_default(),
    };
    println!("Training {}→{}→{} for {} epochs (Adam, lr={}, batch={})",
             train_x.cols, hidden_size, train_y.cols, cfg.epochs, cfg.lr, cfg.batch_size);

    let losses = train(&mut net, &train_x, &train_y, &cfg);

    write_weights(weights_path, &net);
    write_training_log(log_path, &losses);
    println!("Weights saved to {}", weights_path);

    let train_acc = accuracy(&net, &train_x, &train_y);
    let test_acc  = accuracy(&net, &test_x,  &test_y);
    println!("\nTrain accuracy: {:.2}% ({}/{})",
             train_acc * 100.0, (train_acc * train_x.rows as f64).round() as usize, train_x.rows);
    println!("Test  accuracy: {:.2}% ({}/{})",
             test_acc  * 100.0, (test_acc  * test_x.rows as f64).round() as usize, test_x.rows);
}

/// Top-1 classification accuracy: argmax(pred row) == argmax(target row).
fn accuracy(net: &Network, inputs: &Matrix, targets: &Matrix) -> f64 {
    let pred = net.predict(inputs);
    let mut correct = 0usize;
    for i in 0..pred.rows {
        let p_row = &pred.data[i * pred.cols..(i + 1) * pred.cols];
        let t_row = &targets.data[i * targets.cols..(i + 1) * targets.cols];
        let p_argmax = argmax(p_row);
        let t_argmax = argmax(t_row);
        if p_argmax == t_argmax { correct += 1; }
    }
    correct as f64 / pred.rows as f64
}

fn argmax(row: &[f64]) -> usize {
    row.iter().enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}

/// Convert raw MNIST idx files into our processed_*.bin format.
/// `limit = 0` means use all 60 000 train + 10 000 test examples.
fn cmd_prepare_mnist(limit: usize) {
    let raw_dir = "../data/raw/mnist";
    let out_train = "../data/processed_train.bin";
    let out_test  = "../data/processed_test.bin";

    let train_limit = limit;
    // Use 20% of train limit for test by default when subset is requested,
    // matching the natural ~16.7% test/train ratio of full MNIST.
    let test_limit = if limit == 0 { 0 } else { (limit / 5).max(1) };

    println!("Loading MNIST train ({} examples)...",
             if train_limit == 0 { "all 60 000".to_string() } else { train_limit.to_string() });
    let (train_x, train_y) = load_mnist(
        &format!("{raw_dir}/train-images-idx3-ubyte"),
        &format!("{raw_dir}/train-labels-idx1-ubyte"),
        train_limit,
    );
    println!("  -> {} samples, {} inputs, {} classes", train_x.rows, train_x.cols, train_y.cols);
    write_processed_data(out_train, &train_x, &train_y);
    println!("  written {}", out_train);

    println!("Loading MNIST test ({} examples)...",
             if test_limit == 0 { "all 10 000".to_string() } else { test_limit.to_string() });
    let (test_x, test_y) = load_mnist(
        &format!("{raw_dir}/t10k-images-idx3-ubyte"),
        &format!("{raw_dir}/t10k-labels-idx1-ubyte"),
        test_limit,
    );
    println!("  -> {} samples, {} inputs, {} classes", test_x.rows, test_x.cols, test_y.cols);
    write_processed_data(out_test, &test_x, &test_y);
    println!("  written {}", out_test);
}

/// Verify analytical (backprop) gradients against numerical (finite diff) gradients
/// on two combinations:
///   1) Sigmoid hidden + Sigmoid output + MSE loss   (XOR-style network)
///   2) Sigmoid hidden + Softmax output + Cross-Entropy loss   (MNIST-style network)
fn cmd_check_grad() {
    let mut all_pass = true;

    // --- Test 1: 2→4→1 Sigmoid + MSE on XOR -----------------------------------
    {
        let inputs  = Matrix::from_vec(4, 2, vec![0.0, 0.0,  0.0, 1.0,  1.0, 0.0,  1.0, 1.0]);
        let targets = Matrix::from_vec(4, 1, vec![0.0, 1.0, 1.0, 0.0]);
        let mut net = Network::new(
            &[2, 4, 1],
            &[Activation::Sigmoid, Activation::Sigmoid],
        );
        println!("Gradient check #1: 2→4→1 Sigmoid+MSE on XOR:");
        if !verify_gradients(&mut net, &inputs, &targets, Loss::Mse) {
            all_pass = false;
        }
    }

    // --- Test 2: 4→3→3 Sigmoid+Softmax+CrossEntropy on synthetic 3-class data ---
    {
        // 4 samples, 4 input features, 3 classes (one-hot targets, distinct classes).
        let inputs = Matrix::from_vec(4, 4, vec![
            0.10,  0.50, -0.20,  0.30,
            0.40, -0.10,  0.70, -0.30,
           -0.20,  0.30,  0.10, -0.50,
            0.60,  0.20, -0.40,  0.10,
        ]);
        let targets = Matrix::from_vec(4, 3, vec![
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            1.0, 0.0, 0.0,
        ]);
        let mut net = Network::new(
            &[4, 3, 3],
            &[Activation::Sigmoid, Activation::Softmax],
        );
        println!("Gradient check #2: 4→3→3 Sigmoid+Softmax+CE on synthetic data:");
        if !verify_gradients(&mut net, &inputs, &targets, Loss::CrossEntropy) {
            all_pass = false;
        }
    }

    if all_pass {
        println!("PASS");
    } else {
        println!("FAIL");
        std::process::exit(1);
    }
}

/// Write XOR raw data as processed_data.bin (bypasses COBOL for quick test)
fn cmd_generate() {
    let inputs  = Matrix::from_vec(4, 2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]);
    let targets = Matrix::from_vec(4, 1, vec![0.0, 1.0, 1.0, 0.0]);
    let path = "../data/processed_data.bin";
    write_processed_data(path, &inputs, &targets);
    println!("Written {}", path);
}

fn cmd_train(hidden: &[usize]) {
    let data_path    = "../data/processed_data.bin";
    let weights_path = "../data/weights.bin";
    let log_path     = "../logs/training_log.txt";

    println!("Reading data from {} ...", data_path);
    let (inputs, targets) = read_processed_data(data_path);
    println!("Dataset: {} samples, {} inputs, {} outputs", inputs.rows, inputs.cols, targets.cols);

    let sizes: Vec<usize> = std::iter::once(inputs.cols)
        .chain(hidden.iter().copied())
        .chain(std::iter::once(targets.cols))
        .collect();
    let acts: Vec<Activation> = vec![Activation::Sigmoid; sizes.len() - 1];
    let mut net = Network::new(&sizes, &acts);

    let cfg = TrainConfig {
        epochs: 10_000,
        lr: 1.0,
        batch_size: 4,
        loss: Loss::Mse,
        optimizer: Optimizer::Sgd,
    };
    let arch = sizes.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(" -> ");
    println!("Training {} for {} epochs, lr={}", arch, cfg.epochs, cfg.lr);
    let losses = train(&mut net, &inputs, &targets, &cfg);

    write_weights(weights_path, &net);
    println!("Weights saved to {}", weights_path);

    write_training_log(log_path, &losses);
    println!("Log saved to {}", log_path);

    // Quick verification
    println!("\nVerification:");
    let pred = net.predict(&inputs);
    for i in 0..inputs.rows {
        println!("  [{:.0}, {:.0}] -> {:.4}  (target: {:.0})",
                 inputs.get(i, 0), inputs.get(i, 1),
                 pred.get(i, 0), targets.get(i, 0));
    }

    let final_loss = *losses.last().unwrap();
    println!("\nFinal loss: {:.6}", final_loss);
    if final_loss < 0.01 {
        println!("SUCCESS: loss < 0.01");
    } else {
        println!("WARNING: loss >= 0.01 — consider more epochs or a different lr");
    }
}
