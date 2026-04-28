> [🇬🇧 English](../en/02-architecture.md) · 🇷🇺 Русский

# Архитектура

## Пайплайн данных

```
[ data/raw/ ]                                    ←  сырые данные
       │
       │  scripts/download_mnist.sh
       │  data/raw/xor.txt (committed)
       │
       ▼
┌──────────────────────────────────┐
│  COBOL: preprocessor.cob         │
│  - Чтение fixed-format текста    │
│  - Парсинг + нормализация        │
│  - COMP-2 → бинарь               │
└────────────────┬─────────────────┘
                 │  data/processed_*.bin  (all-f64 + magic)
                 ▼
┌──────────────────────────────────┐
│  Rust: io.rs / train.rs          │
│  - Чтение processed_*.bin        │
│  - Forward pass + backprop       │
│  - SGD / Adam                    │
│  - Loss: MSE / CrossEntropy      │
└────────────────┬─────────────────┘
                 │  data/weights.bin  (all-f64 + magic)
                 │  logs/training_log.txt
                 ▼
┌──────────────────────────────────┐
│  COBOL: inference.cob            │
│  - Чтение weights.bin            │
│  - Forward pass на COMP-2        │
│  - Argmax + confusion matrix     │
│  - REPORT SECTION → отчёт        │
└────────────────┬─────────────────┘
                 │
                 ▼
            results/report.txt
```

**Ключевая особенность**: каждая стрелка — это **файл**. Никаких pipes, FFI, сокетов. Это позволяет:

- Отлаживать каждую фазу независимо (открыл `weights.bin` в hex-редакторе → проверил magic + первые веса).
- Использовать любой инструмент для инспекции на границах (нет нужды в специальных дебаггерах).
- Документировать API проекта как формат файла, а не сигнатуру функции.

## Бинарные форматы

Оба основных бинарных файла начинаются одинаково:

```
[4 байта]  ASCII "CRAI"            ← magic, защищает от чтения мусора
[4 байта]  u32 LE = 1              ← версия формата
[...]                              ← дальше формат-специфичный контент
```

Если Rust изменит формат и поднимет версию до 2, COBOL отвергнет файл с понятным сообщением (`"weights.bin: unsupported version 2"`) и `RETURN-CODE = 1` — вместо тихого чтения мусора как `f64`.

### `processed_data.bin`

Используется в трёх вариантах: `processed_data.bin` (XOR), `processed_train.bin`, `processed_test.bin` (MNIST).

```
[ 4 байта ASCII "CRAI" ]
[ 4 байта u32 version ]
[ 8 байт f64 n_inputs    ]    например, 784.0
[ 8 байт f64 n_outputs   ]    например, 10.0
[ 8 байт f64 ] × n_inputs       ← запись 1: входы
[ 8 байт f64 ] × n_outputs      ← запись 1: цели (one-hot для классификации)
[ 8 байт f64 ] × n_inputs       ← запись 2: входы
... до конца файла
```

Размер = 8 + 16 + N · (n_inputs + n_outputs) · 8 байт. Для full MNIST train: 8 + 16 + 60 000 × 794 × 8 ≈ **363 МБ**.

### `weights.bin`

```
[ 4 байта ASCII "CRAI" ]
[ 4 байта u32 version ]
[ 8 байт f64 n_layers ]                на каждый слой:
   [ 8 байт f64 rows ]                  rows = n_out этого слоя
   [ 8 байт f64 cols ]                  cols = n_in этого слоя
   [ 8 байт f64 ] × rows × cols         веса в row-major порядке
   [ 8 байт f64 ] × rows                биасы
```

Для архитектуры 784 → 128 → 10: 24 + (16 + 100 352·8 + 128·8) + (16 + 1 280·8 + 10·8) ≈ **813 КБ**.

### Почему **все** поля как f64

В первой итерации `processed_data.bin` имел смешанный формат: `[u32 n_in][u32 n_out][f64 ...][f64 ...]`. Это казалось логичным (счётчики целые, данные плавающие), но **сломалось в COBOL**: `FILE SECTION` определяет фиксированную длину записи, и смешение u32+f64 в одном файле требует разных FD-блоков или хитрых REDEFINES. Простое решение — записывать **всё как f64**, конвертируя счётчики через `FUNCTION INTEGER` при чтении в COBOL и `as f64`/`as usize` в Rust. Цена — лишние 4 байта на каждом счётчике, копейки в большом файле. Выигрыш — единый код чтения.

## Архитектура нейросети

### XOR

```
inputs (2)  ──[W₀ 4×2 + b₀]──► sigmoid ──[W₁ 1×4 + b₁]──► sigmoid ──► output (1)
```

- 2 входа, 4 нейрона скрытого слоя, 1 выход.
- Активация — sigmoid на обоих слоях.
- Loss — MSE (mean squared error).
- Optimizer — SGD с lr=1.0.
- 10 000 эпох, batch=4 (full batch).

### MNIST

```
pixels (784) ──[W₀ 128×784 + b₀]──► sigmoid ──[W₁ 10×128 + b₁]──► softmax ──► probs (10)
```

- 784 входа (28×28 пикселей нормализованных в [0,1]).
- 128 нейронов скрытого слоя, sigmoid.
- 10 выходов (по числу классов), softmax построчно.
- Loss — categorical cross-entropy.
- Optimizer — Adam с lr=0.001, batch=64.
- 20 эпох.

## Backprop в одной картинке

В `train.rs::compute_gradients` инвариант: переменная `delta` всегда равна `dL/dz_l` (градиент по pre-activation текущего слоя `l`).

**Шаг 1 — инициализация для последнего слоя**:

| Loss | Last activation | Initial `delta` |
|---|---|---|
| MSE | Sigmoid | `2·(p − t) / (b·n_out) ⊙ σ'(z_last)` |
| CrossEntropy | Softmax | `(p − t) / b` |

Для CE+Softmax якобиан softmax при компоновке с CE даёт чистое `(p−t)/b` без явного σ' — это известное упрощение, которое экономит вычисление и улучшает численную устойчивость.

**Шаг 2 — проход назад по слоям** (`l = L−1, L−2, …, 0`):

```
dW_l   =  delta^T · a_prev          ← gradient по весам слоя l
db_l   =  sum_rows(delta)           ← gradient по биасам
если l > 0:
    delta_a_{l−1}  =  delta · W_l                  ← gradient по активации предыдущего слоя
    delta          =  delta_a_{l−1} ⊙ σ'(z_{l−1})  ← gradient по pre-activation предыдущего
```

`a_prev` — активация на входе слоя (= вход сети для слоя 0, иначе output предыдущего).

**Шаг 3 — обновление параметров**:

| Optimizer | Формула обновления |
|---|---|
| SGD | `W ← W − lr · dW` |
| Adam | `m ← β₁·m + (1−β₁)·dW` ; `v ← β₂·v + (1−β₂)·dW²` ; `W ← W − lr · m̂ / (√v̂ + ε)` |

## Что куда пишется

| Файл | Кто пишет | Кто читает |
|---|---|---|
| `data/raw/xor.txt` | пользователь / repo | COBOL preprocessor |
| `data/raw/mnist/*-ubyte` | `download_mnist.sh` | Rust `prepare-mnist` |
| `data/processed_data.bin` (XOR) | COBOL preprocessor | Rust `train` |
| `data/processed_train.bin` (MNIST) | Rust `prepare-mnist` | Rust `train-mnist` |
| `data/processed_test.bin` (MNIST) | Rust `prepare-mnist` | Rust `train-mnist` (validation) + COBOL `inference` |
| `data/weights.bin` | Rust `train`/`train-mnist` | COBOL `inference`/`inference_xor` |
| `logs/training_log.txt` | Rust `train`/`train-mnist` | (опционально) COBOL для чтения по эпохам |
| `results/report.txt` | COBOL `inference`/`inference_xor` | пользователь / CI-проверка |

## Контроль качества

Три уровня тестирования, каждый ловит ошибки на разной глубине:

**1. Unit-тесты** (`cargo test`) — 15 штук.

Проверяют примитивы: матричное умножение на известных значениях, transpose-инволютивность, softmax свойства (sum=1, numerical stability при больших значениях, известные value).

**2. Gradient checking** (`cargo run -- check-grad`).

Численно проверяет, что аналитический backprop совпадает с центрированной разностью `(L(θ+ε) − L(θ−ε)) / 2ε`. Гоняется на двух комбинациях:
- 2→4→1 Sigmoid + MSE
- 4→3→3 Sigmoid + Softmax + CE

Tolerance — 1e-5 для относительной разницы. На практике достигается ~1e-9.

**3. End-to-end smoke-тесты** (`scripts/run_*.sh`).

`run_xor.sh` — полный пайплайн COBOL → Rust → COBOL за ~10 секунд, проверяет наличие `"ALL TESTS PASSED"` в отчёте. `run_mnist.sh` — полный MNIST с проверкой `accuracy ≥ TARGET_ACC` (default 95%).

Этот сэндвич ловит:
- Unit — частные баги в матричных операциях.
- Gradient check — баги в математике backprop. Поймал реальный баг с лишним `.scale(1/b)` в Phase 1.
- E2E — баги интеграции между языками (несовместимые форматы файлов, рассинхронизированные размерности).
