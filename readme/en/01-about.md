> 🇬🇧 English · [🇷🇺 Русский](../ru/01-about.md)

# About the project

## What it is

`cobru_ai` is a trainable neural network implemented **simultaneously in two languages**:

- **Rust** — the computational core. Training, backpropagation, optimisers.
- **COBOL** (GnuCOBOL) — data pipeline and inference. Preprocessing of raw files, forward pass on trained weights, report generation.

Both languages **do real, non-trivial work** — COBOL is not decoration. Rust trains the network and writes weights to a binary file. COBOL reads that file and independently computes the same forward pass on the test set, achieving practically identical accuracy.

## Why

This is a **personal educational project**, an experiment in the spirit of "understand neural network architecture through unconventional constraints". Specifically:

- **No ML libraries** in Rust. No `ndarray`, no `tch`, no `candle`. All matrix operations are written by hand in `matrix.rs`. Backprop — by hand in `train.rs`, no autograd.
- **COBOL does what makes sense in COBOL**: fixed-format binary records, `COMP-2` arithmetic over IEEE 754 doubles, REPORT SECTION for tabular reports.
- **The two languages never call each other directly** — only through files. This gives an honest test of the cross-language contract: file format as API.

The result isn't a state-of-the-art classifier, but a demonstration that the fundamental building blocks of neural networks aren't magic, and that data format is a first-class engineering artefact.

## What's inside (characteristics)

| Property | Implementation |
|---|---|
| **Languages** | Rust 1.80+ (stable), GnuCOBOL 3.2+ |
| **Rust dependencies** | `rayon` (parallelism), `rand` (initialisation). No ML crates. |
| **COBOL dependencies** | Only standard GnuCOBOL: `COMP-2`, `FUNCTION EXP`, REPORT SECTION |
| **Numeric type** | `f64` (Rust) ↔ `COMP-2` (COBOL) — both IEEE 754 double, bit-compatible |
| **Parallelism** | Rayon in matrix operations (~7× speedup on 8 cores) |
| **Vectorisation** | The inner loop in `dot_xt` is shaped for the LLVM auto-vectoriser (no explicit SIMD intrinsics) |
| **Activations** | Sigmoid (element-wise), Softmax (row-wise with numerical stability) |
| **Loss functions** | MSE, cross-entropy with simplified gradient for CE+Softmax |
| **Optimisers** | SGD, Adam (β₁=0.9, β₂=0.999, ε=1e-8) |
| **File format** | Custom binary, all-f64, magic `"CRAI"` + version |
| **Testing** | 15 unit tests + gradient checking + end-to-end smoke tests |

## Current results

- **XOR** (2→4→1, sigmoid, MSE, SGD, 10 000 epochs): final loss ≈ 2.6e-4, all 4 predictions correct.
- **MNIST** (784→128→10, sigmoid + softmax, CE, Adam, 20 epochs):
  - Rust train: **97.59 %** test accuracy in **27 seconds** on Apple Silicon (M-series)
  - COBOL inference: **97.58 %** test accuracy in ~16 minutes (10 000 examples, COMP-2, single-thread)
  - The 0.01 pp difference is a consequence of differing floating-point operation ordering between the two languages.

## What this is NOT

To avoid misunderstanding:

- ❌ **Not production ML.** No REST inference, no quantisation, no ONNX export.
- ❌ **Not the fastest XOR/MNIST in existence.** PyTorch/JAX on a GPU solve MNIST in seconds.
- ❌ **Not a "Learn COBOL in 10 minutes" tutorial.** More like "here's how COBOL can coexist with modern numerical code".
- ❌ **Not a library.** It's a self-contained project with two binaries (a Rust CLI and a set of COBOL programs).

## Where to go next

- [`02-architecture.md`](02-architecture.md) — how the pipeline works, file formats, data-flow diagram
- [`03-usage.md`](03-usage.md) — installation, all commands and scenarios
- [`../../CLAUDE.md`](../../CLAUDE.md) — technical project memory: implementation log, change log, exact formats (Russian)
- [`../../ROADMAP.md`](../../ROADMAP.md) — development plan with per-phase acceptance criteria (Russian)
- [`../ru/01-about.md`](../ru/01-about.md) — Russian version of this document
