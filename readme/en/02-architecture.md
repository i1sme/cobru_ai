> 🇬🇧 English · [🇷🇺 Русский](../ru/02-architecture.md)

# Architecture

## Data pipeline

```
[ data/raw/ ]                                    ←  raw inputs
       │
       │  scripts/download_mnist.sh
       │  data/raw/xor.txt (committed)
       │
       ▼
┌──────────────────────────────────┐
│  COBOL: preprocessor.cob         │
│  - Read fixed-format text        │
│  - Parse + normalise             │
│  - COMP-2 → binary               │
└────────────────┬─────────────────┘
                 │  data/processed_*.bin  (all-f64 + magic)
                 ▼
┌──────────────────────────────────┐
│  Rust: io.rs / train.rs          │
│  - Read processed_*.bin          │
│  - Forward pass + backprop       │
│  - SGD / Adam                    │
│  - Loss: MSE / CrossEntropy      │
└────────────────┬─────────────────┘
                 │  data/weights.bin  (all-f64 + magic)
                 │  logs/training_log.txt
                 ▼
┌──────────────────────────────────┐
│  COBOL: inference.cob            │
│  - Read weights.bin              │
│  - Forward pass on COMP-2        │
│  - Argmax + confusion matrix     │
│  - REPORT SECTION → report       │
└────────────────┬─────────────────┘
                 │
                 ▼
            results/report.txt
```

**Key design choice**: every arrow is a **file**. No pipes, no FFI, no sockets. This buys us:

- Each phase can be debugged independently (open `weights.bin` in a hex editor → check magic + first weights).
- Any tool works at boundaries (no need for special debuggers).
- The cross-language API is documented as a file format, not a function signature.

## Binary formats

Both main binary files start identically:

```
[4 bytes]  ASCII "CRAI"            ← magic, guards against reading garbage
[4 bytes]  u32 LE = 1              ← format version
[...]                              ← format-specific content follows
```

If Rust changes the format and bumps the version to 2, COBOL rejects the file with a clear message (`"weights.bin: unsupported version 2"`) and `RETURN-CODE = 1` — instead of silently reading garbage as `f64`.

### `processed_data.bin`

Used in three variants: `processed_data.bin` (XOR), `processed_train.bin`, `processed_test.bin` (MNIST).

```
[ 4 bytes ASCII "CRAI" ]
[ 4 bytes u32 version ]
[ 8 bytes f64 n_inputs    ]    e.g. 784.0
[ 8 bytes f64 n_outputs   ]    e.g. 10.0
[ 8 bytes f64 ] × n_inputs       ← record 1: inputs
[ 8 bytes f64 ] × n_outputs      ← record 1: targets (one-hot for classification)
[ 8 bytes f64 ] × n_inputs       ← record 2: inputs
... until end of file
```

Size = 8 + 16 + N · (n_inputs + n_outputs) · 8 bytes. For full MNIST train: 8 + 16 + 60 000 × 794 × 8 ≈ **363 MB**.

### `weights.bin`

```
[ 4 bytes ASCII "CRAI" ]
[ 4 bytes u32 version ]
[ 8 bytes f64 n_layers ]                per layer:
   [ 8 bytes f64 rows ]                  rows = n_out of this layer
   [ 8 bytes f64 cols ]                  cols = n_in of this layer
   [ 8 bytes f64 ] × rows × cols         weights in row-major order
   [ 8 bytes f64 ] × rows                biases
```

For a 784 → 128 → 10 architecture: 24 + (16 + 100 352·8 + 128·8) + (16 + 1 280·8 + 10·8) ≈ **813 KB**.

### Why **everything** as f64

In the first iteration, `processed_data.bin` had a mixed format: `[u32 n_in][u32 n_out][f64 ...][f64 ...]`. That seemed sensible (counters as integers, data as floats), but **broke in COBOL**: the `FILE SECTION` defines a fixed record length, and mixing u32+f64 in one file requires either separate FD blocks or tricky REDEFINES. The simple solution: write **everything as f64**, converting counters via `FUNCTION INTEGER` in COBOL and `as f64`/`as usize` in Rust. The cost is 4 extra bytes per counter — pennies in a large file. The gain is a single uniform reader.

## Network architecture

### XOR

```
inputs (2)  ──[W₀ 4×2 + b₀]──► sigmoid ──[W₁ 1×4 + b₁]──► sigmoid ──► output (1)
```

- 2 inputs, 4 hidden neurons, 1 output.
- Sigmoid activation on both layers.
- Loss — MSE (mean squared error).
- Optimiser — SGD with lr=1.0.
- 10 000 epochs, batch=4 (full batch).

### MNIST

```
pixels (784) ──[W₀ 128×784 + b₀]──► sigmoid ──[W₁ 10×128 + b₁]──► softmax ──► probs (10)
```

- 784 inputs (28×28 pixels normalised to [0, 1]).
- 128 hidden neurons, sigmoid.
- 10 outputs (one per class), softmax row-wise.
- Loss — categorical cross-entropy.
- Optimiser — Adam with lr=0.001, batch=64.
- 20 epochs.

## Backprop in one picture

In `train.rs::compute_gradients` the invariant is: the variable `delta` always equals `dL/dz_l` (the gradient w.r.t. the pre-activation of the current layer `l`).

**Step 1 — initialisation for the last layer**:

| Loss | Last activation | Initial `delta` |
|---|---|---|
| MSE | Sigmoid | `2·(p − t) / (b·n_out) ⊙ σ'(z_last)` |
| CrossEntropy | Softmax | `(p − t) / b` |

For CE+Softmax, the softmax Jacobian composed with cross-entropy collapses to a clean `(p−t)/b` without an explicit σ' — a well-known simplification that saves a multiplication and improves numerical stability.

**Step 2 — backward pass through the layers** (`l = L−1, L−2, …, 0`):

```
dW_l   =  delta^T · a_prev          ← gradient w.r.t. weights of layer l
db_l   =  sum_rows(delta)           ← gradient w.r.t. biases
if l > 0:
    delta_a_{l−1}  =  delta · W_l                  ← gradient w.r.t. activation of previous layer
    delta          =  delta_a_{l−1} ⊙ σ'(z_{l−1})  ← gradient w.r.t. pre-activation of previous
```

`a_prev` is the activation feeding into layer `l` (= network input for layer 0, otherwise the previous layer's output).

**Step 3 — parameter update**:

| Optimiser | Update formula |
|---|---|
| SGD | `W ← W − lr · dW` |
| Adam | `m ← β₁·m + (1−β₁)·dW` ; `v ← β₂·v + (1−β₂)·dW²` ; `W ← W − lr · m̂ / (√v̂ + ε)` |

## Who writes what

| File | Written by | Read by |
|---|---|---|
| `data/raw/xor.txt` | user / repo | COBOL preprocessor |
| `data/raw/mnist/*-ubyte` | `download_mnist.sh` | Rust `prepare-mnist` |
| `data/processed_data.bin` (XOR) | COBOL preprocessor | Rust `train` |
| `data/processed_train.bin` (MNIST) | Rust `prepare-mnist` | Rust `train-mnist` |
| `data/processed_test.bin` (MNIST) | Rust `prepare-mnist` | Rust `train-mnist` (validation) + COBOL `inference` |
| `data/weights.bin` | Rust `train`/`train-mnist` | COBOL `inference`/`inference_xor` |
| `logs/training_log.txt` | Rust `train`/`train-mnist` | (optionally) COBOL for per-epoch reading |
| `results/report.txt` | COBOL `inference`/`inference_xor` | user / CI check |

## Quality control

Three layers of testing, each catching bugs at a different depth:

**1. Unit tests** (`cargo test`) — 15 of them.

Cover primitives: matrix multiplication on known values, transpose involutivity, softmax properties (sum=1, numerical stability for large values, known values).

**2. Gradient checking** (`cargo run -- check-grad`).

Numerically verifies that analytical backprop matches the centred finite difference `(L(θ+ε) − L(θ−ε)) / 2ε`. Runs on two combinations:
- 2→4→1 Sigmoid + MSE
- 4→3→3 Sigmoid + Softmax + CE

Tolerance — 1e-5 for relative difference. In practice we observe ~1e-9.

**3. End-to-end smoke tests** (`scripts/run_*.sh`).

`run_xor.sh` — full pipeline COBOL → Rust → COBOL in ~10 seconds, asserts presence of `"ALL TESTS PASSED"` in the report. `run_mnist.sh` — full MNIST with `accuracy ≥ TARGET_ACC` check (default 95%).

This sandwich catches:
- Unit — point bugs in matrix operations.
- Gradient check — bugs in backprop math. Caught a real bug with an extra `.scale(1/b)` in Phase 1.
- E2E — integration bugs between languages (incompatible file formats, mismatched dimensions).
