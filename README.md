> 🇬🇧 English · [🇷🇺 Русский](README.ru.md)

# cobru_ai

> A trainable neural network split across two languages — where **Rust trains**, **COBOL runs inference**, and both sides do real mathematical work.

## TL;DR

```bash
git clone <url> cobru_ai && cd cobru_ai
bash scripts/run_xor.sh      # XOR end-to-end in ~10 seconds
bash scripts/run_mnist.sh    # MNIST → ~97.5 % test accuracy in ~17 minutes
```

## What it is and why

`cobru_ai` is an educational project in which:

- **Rust** implements the training core: matrix operations by hand (no `ndarray`/`tch`/etc.), backpropagation by hand, SGD and Adam optimisers.
- **COBOL** handles data preprocessing and inference: parses raw files, computes the forward pass on `COMP-2` arithmetic, generates reports via REPORT SECTION.
- The two languages communicate **only through binary files** with `"CRAI"` magic and a version field — no FFI, no pipes.

The goal is a deep understanding of neural-network architecture through unconventional constraints. Not SOTA, not production, but **both sides do real work** on two different tasks:

| Task | Architecture | Loss | Optimiser | Test accuracy |
|---|---|---|---|---|
| XOR | 2 → 4 → 1 (sigmoid) | MSE | SGD | 100 % |
| MNIST | 784 → 128 → 10 (sigmoid + softmax) | Cross-entropy | Adam | **97.59 % (Rust) / 97.58 % (COBOL)** |

## Documentation

Detailed docs live in [`readme/en/`](readme/en/) (Russian version in [`readme/ru/`](readme/ru/)):

- 📖 [**About**](readme/en/01-about.md) — what it is, why, characteristics, what it is NOT
- 🏗️ [**Architecture**](readme/en/02-architecture.md) — pipeline, file formats, backprop in one picture
- 🚀 [**Usage guide**](readme/en/03-usage.md) — installation, every CLI command, scenarios, troubleshooting

Additional documents in the root (Russian only — these are working notes for maintainers):

- [`CLAUDE.md`](CLAUDE.md) — technical project memory: implementation log + change log
- [`ROADMAP.md`](ROADMAP.md) — development plan with per-phase acceptance criteria

## Prerequisites

- Rust 1.80+ (`rustup install stable`)
- GnuCOBOL 3.x (`brew install gnu-cobol` / `apt install gnucobol`)
- bash, curl, gunzip

See [`readme/en/03-usage.md`](readme/en/03-usage.md) for details.

## Licence

Educational project. Use freely with attribution.
