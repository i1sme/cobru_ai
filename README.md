# cobru_ai — нейросеть на Rust + COBOL

Учебный проект: обучаемая нейросеть, в которой обе части пайплайна делают
реальную работу.

- **Rust** — вычислительное ядро: матричные операции, обратное распространение
  ошибки, обучение (SGD/Adam, MSE/CrossEntropy, Sigmoid/Softmax).
- **COBOL (GnuCOBOL)** — препроцессинг данных и инференс на обученных весах
  (forward pass в `COMP-2`, классификация с argmax и confusion-matrix через
  REPORT SECTION).

Языки общаются строго через бинарные файлы (`processed_*.bin`, `weights.bin`)
с `"CRAI"`-magic и версией формата.

## Что внутри

| Документ | О чём |
|---|---|
| [`CLAUDE.md`](CLAUDE.md) | Архитектура, форматы файлов, журнал реализации и журнал изменений. **Главный документ проекта.** |
| [`ROADMAP.md`](ROADMAP.md) | План развития (Phase 0…3) и критерии готовности. |

## Быстрый старт

Требуется: `rustc` 1.80+, `cobc` (GnuCOBOL) 3.x, `curl`, `gunzip`, bash.

```bash
# 1. XOR end-to-end (10 секунд):
bash scripts/run_xor.sh

# 2. MNIST end-to-end на subset для итерации (~1 минута):
bash scripts/run_mnist.sh 1000

# 3. MNIST на полных 60 000 / 10 000 — accuracy ≥ 95% (~17 минут,
#    из них Rust 27 секунд, COBOL inference 16 минут):
bash scripts/run_mnist.sh
```

Прямой доступ к Rust CLI:

```bash
cd rust
cargo run --release -- check-grad           # проверка backprop
cargo run --release -- train-mnist 20 128   # тренировка MNIST
cargo test --release                        # 15 unit-тестов
```

## Текущие результаты

- **XOR** (2→4→1, sigmoid, MSE, SGD): loss ≈ 2.6e-4 за 10 000 эпох, все 4
  предсказания корректны.
- **MNIST** (784→128→10, sigmoid+softmax, cross-entropy, Adam): test accuracy
  **97.59 %** (Rust) / **97.58 %** (COBOL inference) на 20 эпохах за 27 секунд.

Подробности и формулы — в `CLAUDE.md`.
