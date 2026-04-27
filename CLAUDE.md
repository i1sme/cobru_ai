# Нейросеть на COBOL + Rust — Рабочий документ

## Цель проекта

Реализовать полноценную обучаемую нейронную сеть, используя **два языка**:
- **Rust** — вычислительное ядро: матричные операции, обратное распространение ошибки, обучение
- **COBOL (GnuCOBOL)** — конвейер данных и инференс: препроцессинг, нормализация, forward pass на обученных весах, отчёт

Оба языка выполняют **реальную, нетривиальную работу**. COBOL — не декорация.

Мотивация: глубокое понимание архитектуры нейросетей через нестандартные ограничения, личное достижение, эксперимент.

---

## Архитектура системы

```
[Сырые данные]
      │
      ▼
┌─────────────────────────┐
│  COBOL: preprocessor.cob │
│  - Чтение fixed-format  │
│  - Валидация записей    │
│  - Нормализация COMP-2  │
│  - Запись processed.bin │
└────────────┬────────────┘
             │ processed_data.bin
             ▼
┌─────────────────────────┐
│  Rust: io.rs            │
│  - Чтение processed.bin │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Rust: matrix.rs        │
│  - f64 матрицы          │
│  - dot product          │
│  - transpose, add       │
│  - Rayon (параллельно)  │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Rust: network.rs       │
│  - Слои и веса          │
│  - Активации (sigmoid,  │
│    ReLU, softmax)       │
│  - Forward pass         │
└────────────┬────────────┘
             │
             ▼
┌─────────────────────────┐
│  Rust: train.rs         │
│  - Backpropagation      │
│    (вручную, без либ)   │
│  - Mini-batch SGD       │
│  - Loss: MSE / BCE      │
│  - Лог эпох → log.txt   │
└────────────┬────────────┘
             │ weights.bin + training_log.txt
             ▼
┌─────────────────────────┐
│  COBOL: inference.cob   │
│  - Загрузка весов       │
│  - Forward pass COMP-2  │
│  - Sigmoid вручную      │
│  - REPORT SECTION       │
│  - Вывод предсказаний   │
└─────────────────────────┘
```

---

## Структура файлов проекта

```
/
├── CLAUDE.md                  ← этот файл
├── ROADMAP.md                 ← план развития
├── scripts/
│   ├── run_xor.sh             — end-to-end XOR пайплайн (preprocessor→train→inference)
│   ├── download_mnist.sh      — скачивание MNIST idx-файлов в data/raw/mnist/
│   └── run_mnist.sh           — end-to-end MNIST пайплайн с проверкой accuracy ≥95%
├── rust/
│   ├── Cargo.toml
│   └── src/
│       ├── main.rs            — точка входа, CLI
│       ├── matrix.rs          — матричные операции
│       ├── network.rs         — структура сети
│       ├── activations.rs     — функции активации
│       ├── train.rs           — обучение, backprop
│       └── io.rs              — чтение/запись файлов
├── cobol/
│   ├── preprocessor.cob       — препроцессинг XOR-данных в processed_data.bin
│   ├── inference.cob          — обобщённый классификатор (MNIST: argmax + confusion matrix)
│   └── inference_xor.cob      — XOR-регрессор с PASS/FAIL отчётом
├── data/
│   ├── raw/                   — исходные данные (XOR и др.)
│   ├── processed_data.bin     — после COBOL-препроцессора
│   └── weights.bin            — веса после Rust-обучения
├── logs/
│   └── training_log.txt       — loss по эпохам (Rust пишет)
└── results/
    └── report.txt             — финальный отчёт (COBOL пишет)
```

---

## Форматы файлов обмена

### processed_data.bin
Бинарный файл. Все поля — IEEE 754 double (8 байт LE), чтобы COBOL читал записями фиксированной длины.
```
Magic+version: [4B ASCII "CRAI"][4B u32 LE version=1]
Заголовок:     [f64: N_inputs][f64: N_outputs]
Каждая запись: [f64 * N_inputs: входы][f64 * N_outputs: цели]
```

### weights.bin
Бинарный файл. Все поля кроме magic — IEEE 754 double (8 байт LE).
```
Magic+version: [4B ASCII "CRAI"][4B u32 LE version=1]
[f64: кол-во слоёв]
для каждого слоя:
  [f64: rows][f64: cols]
  [f64 * rows * cols: веса]
  [f64 * rows: биасы]
```

### training_log.txt
Текстовый файл, одна строка на эпоху:
```
EPOCH 001 LOSS 0.487293
EPOCH 002 LOSS 0.341820
...
```
Формат фиксированной ширины — чтобы COBOL мог читать его без проблем.

---

## Технические условия

### Rust
- Версия: stable (последняя)
- Зависимости: `rayon` (параллелизм), `rand` (инициализация весов)
- Никаких ML-библиотек (ndarray, tch, candle и т.д.)
- Все матричные операции — вручную в `matrix.rs`
- Backprop — вручную в `train.rs`, без автодифференцирования
- Типы: `f64` везде для числовой точности

### COBOL
- Компилятор: GnuCOBOL (cobc)
- Все вещественные числа: `COMP-2` (IEEE 754 double)
- Препроцессор должен корректно нормализовать в диапазон [0, 1]
- Инференс реализует полный forward pass — не просто загрузку весов
- Sigmoid вычисляется через COBOL-арифметику (разрешено использовать FUNCTION EXP)
- Отчёт оформляется через REPORT SECTION

### Общие правила
- Файлы обмена создаются только на **границах** фаз (не внутри обучающего цикла)
- Никакого прямого вызова Rust из COBOL и наоборот — только файлы
- Порядок запуска: `cobc preprocessor` → `cargo run -- train` → `cobc inference`

---

## Первая задача: XOR

Входные данные:
```
0 0 → 0
0 1 → 1
1 0 → 1
1 1 → 0
```

Архитектура сети: 2 → 4 → 1 (входной, один скрытый, выходной)
Активация скрытого слоя: sigmoid
Активация выхода: sigmoid
Loss: MSE
Эпох: 10 000
Learning rate: **1.0** (0.1 слишком мал для двух sigmoid-слоёв — градиент затухает)

Критерий успеха: loss < 0.01, все четыре предсказания COBOL-инференса корректны (< 0.1 для нуля, > 0.9 для единицы).

---

## Журнал реализации

> Этот раздел обновляется по мере работы. Каждый реализованный компонент фиксируется здесь с кратким описанием и статусом.

| Компонент | Статус | Заметки |
|---|---|---|
| Структура проекта | ✅ Готово | CLAUDE.md создан |
| `matrix.rs` | ✅ Готово | dot, transpose, add_bias, map, Rayon |
| `activations.rs` | ✅ Готово | sigmoid, sigmoid_deriv, relu, relu_deriv |
| `network.rs` | ✅ Готово | Layer, Network, forward_cache |
| `train.rs` | ✅ Готово | backprop вручную, mini-batch SGD, MSE |
| `io.rs` | ✅ Готово | processed_data.bin, weights.bin (all-f64), training_log.txt |
| `main.rs` | ✅ Готово | CLI: generate / train |
| `preprocessor.cob` | ✅ Готово | читает xor.txt, пишет processed_data.bin |
| `inference.cob` | ✅ Готово | читает weights.bin, forward pass COMP-2, отчёт |
| Тест XOR end-to-end | ✅ Готово | `scripts/run_xor.sh` зелёный, loss≈2.6e-4, все 4 предсказания верны |
| Magic+version в файлах | ✅ Готово | `"CRAI"` + u32=1 в начале `processed_data.bin` и `weights.bin`, валидируется обоими языками |
| Gradient checking | ✅ Готово | `cargo run -- check-grad`, max rel diff < 2e-9 для MSE+Sigmoid и CE+Softmax |
| Unit-тесты | ✅ Готово | 15 тестов: 10 для matrix (вкл. dot_xt × 3), 5 для softmax. `cargo test` зелёный |
| MNIST data pipeline | ✅ Готово | `scripts/download_mnist.sh` + `cargo run -- prepare-mnist [N]` |
| Softmax + Cross-entropy | ✅ Готово | Row-wise softmax с numerical stability, CE-loss с упрощённым градиентом для CE+Softmax |
| Adam optimizer | ✅ Готово | β1=0.9, β2=0.999, ε=1e-8 по умолчанию |
| COBOL classifier | ✅ Готово | argmax + 10×10 confusion matrix + per-class accuracy на любом тестовом файле |
| **MNIST end-to-end** | ✅ **97.58%** | `scripts/run_mnist.sh`: download → prepare → train → COBOL inference → проверка accuracy ≥ TARGET_ACC |
| COBOL inference конфигурируем | ✅ Готово | Пути через env: `WEIGHTS_FILE`, `TEST_FILE`, `REPORT_FILE` |
| Auto-vec dot_xt | ✅ Готово | Forward training ускорен ×1.56: 42с → 27с на 20 эпох full MNIST |
| REPORT SECTION | ✅ Готово | Отчёт MNIST через декларативный COBOL Report Writer (RD/INITIATE/GENERATE/TERMINATE) |
| REPORT SECTION | ✅ Готово | Отчёт MNIST через декларативный COBOL Report Writer (RD/INITIATE/GENERATE/TERMINATE) |

---

## Журнал изменений

> Любое значимое изменение архитектуры, формата файлов или логики фиксируется здесь.

| Дата | Изменение | Причина |
|---|---|---|
| 2026-04-25 | Создан CLAUDE.md, определена архитектура | Старт проекта |
| 2026-04-25 | Реализованы все компоненты, XOR обучен и верифицирован | Первая итерация |
| 2026-04-25 | weights.bin: все поля хранятся как f64 (не u32+f64) | COBOL читает записи фиксированной длины — смешанные типы невозможны без усложнений |
| 2026-04-25 | lr изменён с 0.1 на 1.0 | С двумя sigmoid-слоями градиент затухает; lr=0.1 слишком медленно для сходимости за 10k эпох |
| 2026-04-25 | processed_data.bin: u32-заголовки заменены на f64 (шаг 0.1 ROADMAP) | COBOL пишет записями фиксированной длины — смешанные типы давали мусор в `n_outputs`. Теперь COBOL preprocessor → Rust train работает без `cargo run -- generate` |
| 2026-04-25 | Удалён мёртвый код: `Matrix::add`/`mean`, `Activation::ReLU`, `relu`/`relu_deriv`, `read_weights` (шаг 0.4 ROADMAP) | `cargo build` теперь без warnings; YAGNI — добавим обратно, когда понадобится |
| 2026-04-25 | COBOL `inference.cob` обобщён через плоские массивы и offset'ы по слоям (шаг 0.3 ROADMAP) | Архитектура читается из `weights.bin`, не зашита в код. Лимиты: 8 слоёв × 1024 нейрона × 1 048 576 весов суммарно. Один и тот же бинарник проверен на 2→4→1 и 2→8→4→1 |
| 2026-04-25 | `cargo run -- train [hidden_sizes...]` принимает размеры скрытых слоёв через CLI | Для тестирования произвольных архитектур без правки кода |
| 2026-04-25 | Добавлен `scripts/run_xor.sh` (шаг 0.2 ROADMAP) | Полный end-to-end на чистой ФС: COBOL preprocessor → Rust train → COBOL inference, exit 0 при «ALL TESTS PASSED» |
| 2026-04-25 | Magic number `"CRAI"` + u32 version=1 в начале `processed_data.bin` и `weights.bin` (шаг 1.1 ROADMAP) | Защита от молчаливого чтения мусора при изменении формата. И COBOL, и Rust явно отвергают файл с битым magic с понятным сообщением (exit 1) |
| 2026-04-25 | Добавлены unit-тесты для `matrix.rs` (шаг 1.3 ROADMAP) | 7 тестов: `dot` × 2, `transpose`, `add_bias`, `sum_rows`, `mul_elem`, `sub`. `cargo test` зелёный — основа для безопасных изменений матричной алгебры |
| 2026-04-25 | Добавлен gradient checking (`cargo run -- check-grad`, шаг 1.2 ROADMAP) | Ловит ошибки backprop через сравнение аналитических градиентов с численными |
| 2026-04-25 | **Исправлен баг backprop**: убрано лишнее `.scale(1/b)` в `dw`/`db` | Найден через gradient checking — analytical был в `b` раз меньше numerical. `delta` уже содержит `1/b` через averaging в MSE loss; повторное деление давало эффективный lr×(1/b). После фикса XOR сходится в ~2 раза быстрее с тем же lr=1.0 (final loss 2.6e-4 вместо 1.4e-3) |
| 2026-04-25 | Добавлены MNIST data pipeline: `scripts/download_mnist.sh` + `cargo run -- prepare-mnist [N]` (шаг 2.1 ROADMAP) | Скачивает idx-файлы с PyTorch S3 mirror, парсит big-endian заголовки, нормализует пиксели в [0,1] и кодирует метки one-hot. Результат — `processed_train.bin`/`processed_test.bin` в стандартном all-f64 формате с magic+version. Поддерживает subset через первый аргумент |
| 2026-04-25 | Добавлены `Activation::Softmax` + `Loss::CrossEntropy` (шаг 2.2 ROADMAP) | Softmax — построчная операция, применяется только в forward для последнего слоя; для CE+Softmax используется упрощение `dL/dz_last = (pred − target)/batch`. Backprop переписан в функцию `compute_gradients`, общую для `train` и `verify_gradients`. Расширенный gradient check проходит для обеих комбинаций (max rel diff 6.6e-9 для CE+Softmax). 5 unit-тестов для `softmax_row` (sum=1, числовая устойчивость, invariance under shift, известные значения) |
| 2026-04-25 | Добавлен Adam optimizer + команда `train-mnist` (шаг 2.3 ROADMAP) | `Optimizer { Sgd, Adam{β1, β2, ε} }` в TrainConfig. Adam-состояние (m, v, step) живёт внутри `train()`, не сериализуется. Подтверждение работоспособности: subset MNIST (1000 train / 200 test), 30 эпох, 784→128→10, lr=0.001, batch=64 → **test accuracy 91%** (критерий ≥80% выполнен). Gradient check остался PASS — Adam меняет update, не градиент |
| 2026-04-25 | `inference.cob` переписан в обобщённый классификатор (шаг 2.4 ROADMAP) | Читает weights.bin + processed_test.bin, делает forward pass любой архитектуры, argmax по выходам, считает accuracy + per-class accuracy + 10×10 confusion matrix. Старый XOR-инференс перенесён в `inference_xor.cob` чтобы `run_xor.sh` продолжал работать |
| 2026-04-25 | **Phase 2 закрыта**: full MNIST end-to-end (шаг 2.5 ROADMAP) | Полный 60k train / 10k test. Rust 20 эпох за **42 секунды** (Adam, softmax+CE, 784→128→10) → train acc 99.79%, test acc **97.59%**. COBOL inference на 10 000 test за **16м29с** (однопоточно, COMP-2) → accuracy **97.58%** (Δ 0.01% от Rust из-за float-арифметики). **Критерий ≥95% перевыполнен на 2.58 п.п.** Confusion matrix корректна (диагональ доминирует). Добавлен `scripts/run_mnist.sh` с автоматической проверкой accuracy ≥ TARGET_ACC |
| 2026-04-25 | COBOL inference: пути через env vars (шаг 3.1 ROADMAP) | `WEIGHTS_FILE`, `TEST_FILE`, `REPORT_FILE` — переопределяют дефолтные `../data/*` и `../results/*`. Реализовано через `ASSIGN TO data-name` + `ACCEPT FROM ENVIRONMENT` перед `OPEN`. Несуществующий путь → COBOL status 35 с понятным сообщением. Это даёт возможность встраивать COBOL-инференс в произвольные пайплайны без перекомпиляции |
| 2026-04-25 | `Matrix::dot_xt(other)` — `self · other^T` без материализации транспонирования (шаг 3.2 ROADMAP) | Inner loop делает `sum += a_row[t] * b_row[t]` по contiguous slices обеих строк → LLVM auto-vectorizer применяет SIMD без явных intrinsics. Используется в `forward_full`. Эффект: **20 эпох full MNIST с 42с до 27с** (×1.56 wall-time, ×1.55 user-time). Accuracy не пострадала (97.68% test, в пределах randomness инициализации). Без новых зависимостей. 3 unit-теста (`dot_xt_known_values`, `_matches_dot_with_transpose`, `_non_square_shapes`) |
| 2026-04-26 | **Phase 3 закрыта**: REPORT SECTION в `inference.cob` (шаг 3.3 ROADMAP) | `WRITE-REPORT` переписан декларативно: `RD MNIST-REPORT` + типизированные группы (`REPORT HEADING`, `DETAIL`, конец как `DETAIL` чтобы избежать паддинга PAGE LIMIT). `INITIATE` / `GENERATE` / `TERMINATE` вместо ручных `WRITE`. Ловушки fixed-format COBOL: длинные `VALUE`-литералы (>72 символов в строке исходника) обрезаются молча — решается выносом в WORKING-STORAGE через `VALUE ALL "="` или split FILLER. Таким образом выполнено явное требование оригинального CLAUDE.md «Отчёт оформляется через REPORT SECTION» |
| 2026-04-26 | **Phase 3 закрыта**: REPORT SECTION в `inference.cob` (шаг 3.3 ROADMAP) | `WRITE-REPORT` переписан декларативно: `RD MNIST-REPORT` + типизированные группы (`REPORT HEADING`, `DETAIL`, конец как `DETAIL` чтобы избежать паддинга PAGE LIMIT). `INITIATE` / `GENERATE` / `TERMINATE` вместо ручных `WRITE`. Ловушки fixed-format COBOL: длинные `VALUE`-литералы (>72 символов в строке исходника) обрезаются молча — решается выносом в WORKING-STORAGE через `VALUE ALL "="` или split FILLER. Таким образом выполнено явное требование оригинального CLAUDE.md «Отчёт оформляется через REPORT SECTION» |

---

## Важные решения и их причины

**Почему файлы, а не pipes или FFI?**
Простота отладки. Каждый файл обмена можно проверить независимо. Это важно при работе с двумя языками, которые плохо знакомы друг с другом.

**Почему binary, а не CSV для обмена?**
COBOL умеет читать бинарные записи фиксированной длины — это его родная стихия. CSV потребовал бы парсинга, binary — нет.

**Почему Rayon, а не ручные потоки?**
Rayon даёт параллелизм данных без сложного управления потоками. Матричные умножения по строкам параллелизуются тривиально.

**Почему XOR как первая задача?**
Минимальные данные, но требует скрытого слоя — без него XOR не решается. Это честная проверка всей цепочки.

---

## Окружение разработки

- ОС: macOS (пользователь) + Linux sandbox (Claude)
- Rust: установить через rustup если не установлен
- GnuCOBOL: `brew install gnu-cobol` (macOS) или `apt install gnucobol` (Linux)
- Проверка: `rustc --version`, `cobc --version`

---

## Что делать при возобновлении работы

1. Прочитать этот файл целиком
2. Посмотреть журнал реализации — что готово, что нет
3. Проверить журнал изменений — были ли изменения архитектуры
4. Продолжить с первого незавершённого компонента
5. После каждого реализованного компонента обновить таблицу журнала
