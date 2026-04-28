> 🇬🇧 English · [🇷🇺 Русский](../ru/03-usage.md)

# Usage guide

## Prerequisites

| Tool | Version | Install (macOS) | Install (Linux) |
|---|---|---|---|
| Rust toolchain | 1.80+ stable | `curl https://sh.rustup.rs -sSf \| sh` | same |
| GnuCOBOL | 3.x | `brew install gnu-cobol` | `apt install gnucobol` |
| `curl`, `gunzip`, `bash` | — | preinstalled | preinstalled |

Sanity check:
```bash
rustc --version    # should print rustc 1.80.0 or newer
cobc --version     # should print cobc (GnuCOBOL) 3.2.0 or newer
```

## Clone and first run

```bash
git clone <url> cobru_ai
cd cobru_ai

# XOR end-to-end (~10 seconds)
bash scripts/run_xor.sh
```

You should see `RESULT: ALL TESTS PASSED` and an exit code of 0.

## Main scenarios

### Scenario 1: XOR

The fastest smoke test for the whole pipeline. Runs COBOL preprocessor → Rust train → COBOL XOR inference.

```bash
bash scripts/run_xor.sh
```

What happens:

1. Stale artefacts are removed (`data/processed_data.bin`, `data/weights.bin`, `results/report.txt`)
2. `cobol/preprocessor.cob` and `cobol/inference_xor.cob` are compiled
3. `./preprocessor` reads `data/raw/xor.txt` and writes `data/processed_data.bin`
4. `cargo run --release -- train` trains a 2→4→1 sigmoid network with MSE loss
5. `./inference_xor` reads `weights.bin` and runs forward pass on 4 XOR cases
6. The script greps for `"ALL TESTS PASSED"` in the report and returns the corresponding exit code

### Scenario 2: MNIST on a subset (fast iteration)

```bash
# Prepare a 1000 train / 200 test subset
bash scripts/run_mnist.sh 1000
```

This is the full pipeline:
1. Download MNIST (idempotent, skipped if already present)
2. Convert idx files into `processed_*.bin` (subset)
3. Compile the COBOL inference
4. Train (Adam + softmax + CE, 20 epochs, ~3 seconds)
5. Run COBOL inference on the test set (~10 seconds for 200 examples)
6. Verify accuracy ≥ TARGET_ACC

The default `TARGET_ACC` is 95%, but a 1k subset typically reaches only ~85-91%, so the script may fail. Lower the threshold:

```bash
TARGET_ACC=80 bash scripts/run_mnist.sh 1000
```

### Scenario 3: Full MNIST (final benchmark)

```bash
bash scripts/run_mnist.sh
```

Full 60 000 train / 10 000 test. Timing:
- Rust prepare + train: ~30 seconds
- COBOL inference: **~16 minutes** (10 000 examples through COMP-2 forward pass; single core)
- Total: ~17 minutes

Expected: test accuracy ≈ **97.5 %**.

Tunable via env vars:

```bash
EPOCHS=30 HIDDEN=256 TARGET_ACC=98 bash scripts/run_mnist.sh
```

## Direct Rust CLI

```bash
cd rust

# Generate XOR processed_data.bin without COBOL (quick debugging)
cargo run --release -- generate

# Train XOR (default 2→4→1; pass other hidden sizes as arguments)
cargo run --release -- train
cargo run --release -- train 8 4              # architecture 2 → 8 → 4 → 1

# Prepare MNIST from idx files
cargo run --release -- prepare-mnist           # full
cargo run --release -- prepare-mnist 1000      # subset

# Train MNIST classifier
cargo run --release -- train-mnist             # default: 20 epochs, hidden=128
cargo run --release -- train-mnist 30 256      # 30 epochs, hidden=256

# Numerical backprop verification (run after ANY change to the math code)
cargo run --release -- check-grad

# Unit tests for matrix operations and softmax
cargo test --release
```

**Important**: always `--release`. The debug build is 30-100× slower for matrix work; on full MNIST it's the difference between "42 seconds" and "~30 minutes".

## Direct COBOL invocation

```bash
cd cobol

# Compile
cobc -x -o preprocessor   preprocessor.cob
cobc -x -o inference      inference.cob
cobc -x -o inference_xor  inference_xor.cob

# Run (defaults expect ../data/...)
./preprocessor
./inference         # MNIST classifier
./inference_xor     # XOR regressor
```

### Configuring paths via env vars

`inference` reads three files via environment variables. If a variable is unset, a default is used:

| Variable | Default | Purpose |
|---|---|---|
| `WEIGHTS_FILE` | `../data/weights.bin` | network weights |
| `TEST_FILE` | `../data/processed_test.bin` | test set |
| `REPORT_FILE` | `../results/report.txt` | output report path |

Example of embedding into a custom pipeline:

```bash
WEIGHTS_FILE=/opt/my-models/v3.bin \
TEST_FILE=/opt/my-data/test.bin \
REPORT_FILE=/opt/my-reports/v3-test.txt \
  ./inference
```

Useful for:
- A/B testing two models (run twice with different `WEIGHTS_FILE`)
- Inference on alternate test sets without recompilation

If a path doesn't exist, COBOL emits `status = 35` and exits with code 1:

```
$ TEST_FILE=/nonexistent ./inference
libcob: error: file does not exist (status = 35) for file TEST-FILE ('/nonexistent')
```

## What's in the repo vs. what's regenerated

Committed:
- All source code (Rust + COBOL)
- Documentation (CLAUDE.md, ROADMAP.md, readme/)
- Scripts
- `data/raw/xor.txt` — 4-line XOR truth table

Regenerated (in `.gitignore`):
- `rust/target/` — Cargo build (`cargo build`)
- `cobol/preprocessor`, `cobol/inference`, `cobol/inference_xor` — compiled COBOL binaries
- `data/raw/mnist/*-ubyte` — MNIST idx files (~55 MB; via `download_mnist.sh`)
- `data/processed_data.bin`, `data/processed_train.bin`, `data/processed_test.bin` — derived binaries
- `data/weights.bin` — trained weights
- `logs/training_log.txt` — training log
- `results/report.txt` — COBOL inference report

Full clean rebuild from scratch:

```bash
cargo clean
rm -rf data/raw/mnist data/processed_*.bin data/weights.bin
rm -rf logs results cobol/preprocessor cobol/inference cobol/inference_xor

bash scripts/run_xor.sh        # should pass
bash scripts/run_mnist.sh 1000 # subset; quick MNIST pipeline check
```

## Troubleshooting

### COBOL compiles but crashes on read

Most likely `weights.bin` or `processed_test.bin` is corrupted or missing. Check the magic bytes:

```bash
xxd data/weights.bin | head -1
# Should start with: 4352 4149 0100 0000  ...   (= "CRAI" + version 1)
```

If the first 4 bytes aren't `CRAI`, the file was generated by an older Rust version or is corrupted. Regenerate.

### Rust trains, but loss doesn't drop

Run `cargo run --release -- check-grad`. If max relative diff > 1e-5, there's a backprop bug. If ≤ 1e-5, backprop is correct, but the architecture / lr / loss function may be unsuitable.

### COBOL inference produces garbage in the report

Most likely the network dimensions don't match the test data. Check that `processed_test.bin` and `weights.bin` come from the same configuration (same training run).

### `the following files have staged content different from both...` on `git rm`

macOS bash 3.2 plus git: add `-f`:
```bash
git rm --cached -rf <path>
```

## Performance

On Apple Silicon (M-series, 8 cores), Rust release:

| Operation | Wall-time |
|---|---|
| `cargo build --release` (cold) | ~5 s |
| `cargo test --release` (15 tests) | < 1 s |
| `cargo run -- check-grad` | < 1 s |
| XOR full pipeline | ~10 s (mostly COBOL compilation) |
| MNIST prepare (full) | ~3 s |
| MNIST train, 1 epoch | ~2.3 s |
| MNIST train, 20 epochs | ~27 s |
| COBOL inference, 200 test | ~10 s |
| COBOL inference, 10 000 test | **~16 min** |

COBOL inference is the wall-time bottleneck. This is intentional — `COMP-2` arithmetic, single-thread, no SIMD. Suitable for demonstration, not production.
