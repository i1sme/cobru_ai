> [🇬🇧 English](../en/03-usage.md) · 🇷🇺 Русский

# Гайд по использованию

## Что нужно установить

| Инструмент | Версия | Как поставить (macOS) | Как поставить (Linux) |
|---|---|---|---|
| Rust toolchain | 1.80+ stable | `curl https://sh.rustup.rs -sSf \| sh` | то же |
| GnuCOBOL | 3.x | `brew install gnu-cobol` | `apt install gnucobol` |
| `curl`, `gunzip`, `bash` | — | предустановлены | предустановлены |

Проверка:
```bash
rustc --version    # должно быть rustc 1.80.0 или выше
cobc --version     # должно быть cobc (GnuCOBOL) 3.2.0 или выше
```

## Клонирование и первый запуск

```bash
git clone <url> cobru_ai
cd cobru_ai

# XOR end-to-end (~10 секунд)
bash scripts/run_xor.sh
```

Должно вывести `RESULT: ALL TESTS PASSED` и завершиться с exit code 0.

## Основные сценарии

### Сценарий 1: XOR

Самый быстрый smoke-тест всего пайплайна. Запускает COBOL preprocessor → Rust train → COBOL XOR-инференс.

```bash
bash scripts/run_xor.sh
```

Что происходит:

1. Удаляются прошлые артефакты (`data/processed_data.bin`, `data/weights.bin`, `results/report.txt`)
2. Компилируются `cobol/preprocessor.cob` и `cobol/inference_xor.cob`
3. `./preprocessor` читает `data/raw/xor.txt`, пишет `data/processed_data.bin`
4. `cargo run --release -- train` обучает 2→4→1 sigmoid сеть на MSE-loss
5. `./inference_xor` читает `weights.bin`, делает forward pass на 4 XOR-кейсах
6. Скрипт grep'ает `"ALL TESTS PASSED"` в отчёте, возвращает соответствующий exit-код

### Сценарий 2: MNIST на subset (для быстрой итерации)

```bash
# Подготовить subset 1000 train / 200 test
bash scripts/run_mnist.sh 1000
```

Это полный пайплайн:
1. Скачать MNIST (если ещё нет; idempotent)
2. Конвертировать idx-файлы в `processed_*.bin` (subset)
3. Скомпилировать COBOL inference
4. Обучить (Adam + softmax + CE, 20 эпох, ~3 секунды)
5. Запустить COBOL inference на test-выборке (~10 секунд для 200 примеров)
6. Проверить, что accuracy ≥ TARGET_ACC

Default `TARGET_ACC` = 95%, но для subset обычно достижимо ~85-91%, поэтому скрипт может фейлиться. Запускайте с пониженным порогом:

```bash
TARGET_ACC=80 bash scripts/run_mnist.sh 1000
```

### Сценарий 3: MNIST полный (для финального бенча)

```bash
bash scripts/run_mnist.sh
```

Полные 60 000 train / 10 000 test. Время:
- Rust prepare + train: ~30 секунд
- COBOL inference: **~16 минут** (10 000 примеров через COMP-2 forward pass; одно ядро)
- Итого: ~17 минут

Ожидаемый результат: test accuracy ≈ **97.5 %**.

Параметры можно настроить через env vars:

```bash
EPOCHS=30 HIDDEN=256 TARGET_ACC=98 bash scripts/run_mnist.sh
```

## Прямой запуск Rust CLI

```bash
cd rust

# Сгенерировать XOR processed_data.bin без COBOL (быстрая отладка)
cargo run --release -- generate

# Обучить XOR (по умолчанию 2→4→1; можно задать другие размеры скрытых слоёв)
cargo run --release -- train
cargo run --release -- train 8 4              # архитектура 2 → 8 → 4 → 1

# Подготовить MNIST из idx-файлов
cargo run --release -- prepare-mnist           # full
cargo run --release -- prepare-mnist 1000      # subset

# Обучить MNIST классификатор
cargo run --release -- train-mnist             # default: 20 эпох, hidden=128
cargo run --release -- train-mnist 30 256      # 30 эпох, hidden=256

# Численная проверка backprop (запускайте после ЛЮБОГО изменения math кода)
cargo run --release -- check-grad

# Юнит-тесты матричных операций и softmax
cargo test --release
```

**Важно**: всегда `--release`. Debug-сборка для матричных операций медленнее в 30-100 раз; на full MNIST разница «42 секунды» vs «~30 минут».

## Прямой запуск COBOL

```bash
cd cobol

# Компиляция
cobc -x -o preprocessor   preprocessor.cob
cobc -x -o inference      inference.cob
cobc -x -o inference_xor  inference_xor.cob

# Запуск (с дефолтными путями к ../data/...)
./preprocessor
./inference         # MNIST классификатор
./inference_xor     # XOR регрессор
```

### Конфигурация путей через env vars

`inference` читает три файла через переменные окружения. Если переменная не задана — используется default:

| Переменная | Default | Что |
|---|---|---|
| `WEIGHTS_FILE` | `../data/weights.bin` | веса сети |
| `TEST_FILE` | `../data/processed_test.bin` | тестовая выборка |
| `REPORT_FILE` | `../results/report.txt` | путь куда писать отчёт |

Пример встраивания в свой пайплайн:

```bash
WEIGHTS_FILE=/опт/моих/моделей/v3.bin \
TEST_FILE=/опт/моих/данных/test.bin \
REPORT_FILE=/опт/моих/отчётов/v3-test.txt \
  ./inference
```

Это полезно для:
- A/B-тестирования двух моделей (запускаешь дважды с разными `WEIGHTS_FILE`)
- Inference на других тестовых наборах без перекомпиляции

При несуществующем пути COBOL даёт ошибку `status = 35` и завершается с кодом 1:

```
$ TEST_FILE=/nonexistent ./inference
libcob: error: file does not exist (status = 35) for file TEST-FILE ('/nonexistent')
```

## Что лежит в репозитории, а что генерится

В git закоммичено:
- Весь исходный код (Rust + COBOL)
- Документация (CLAUDE.md, ROADMAP.md, readme/)
- Скрипты
- `data/raw/xor.txt` — 4 строки XOR

Генерируется (в `.gitignore`):
- `rust/target/` — сборка Cargo (`cargo build`)
- `cobol/preprocessor`, `cobol/inference`, `cobol/inference_xor` — скомпилированные бинарники COBOL
- `data/raw/mnist/*-ubyte` — MNIST idx-файлы (~55 МБ; `download_mnist.sh`)
- `data/processed_data.bin`, `data/processed_train.bin`, `data/processed_test.bin` — производные бинари
- `data/weights.bin` — обученные веса
- `logs/training_log.txt` — лог обучения
- `results/report.txt` — отчёт COBOL-инференса

Полная регенерация с нуля:

```bash
cargo clean
rm -rf data/raw/mnist data/processed_*.bin data/weights.bin
rm -rf logs results cobol/preprocessor cobol/inference cobol/inference_xor

bash scripts/run_xor.sh        # должен пройти
bash scripts/run_mnist.sh 1000 # subset; быстрая проверка MNIST-пайплайна
```

## Отладка

### COBOL компилируется но падает на чтении

Скорее всего повреждён или удалён `weights.bin` или `processed_test.bin`. Проверьте magic-байты:

```bash
xxd data/weights.bin | head -1
# Должно начинаться с: 4352 4149 0100 0000  ...   (= "CRAI" + version 1)
```

Если первые 4 байта не `CRAI` — файл сгенерирован старой версией Rust или повреждён. Регенерируйте.

### Rust тренируется, но loss не падает

Запустите `cargo run --release -- check-grad`. Если max relative diff > 1e-5 — есть баг в backprop. Если ≤ 1e-5 — backprop корректен, но архитектура/lr/loss-функция могут быть неподходящими.

### COBOL inference выдаёт мусор в отчёте

Скорее всего размерности сети не совпадают с размерами test-данных. Проверьте, что `processed_test.bin` и `weights.bin` сгенерированы из одной и той же конфигурации (одна и та же команда обучения подряд).

### Ошибка `the following files have staged content different from both...` при `git rm`

Это macOS bash 3.2 вместе с git: добавьте флаг `-f`:
```bash
git rm --cached -rf <path>
```

## Производительность

На M-серии Apple Silicon (8 cores), Rust release:

| Операция | Время |
|---|---|
| `cargo build --release` (с нуля) | ~5 сек |
| `cargo test --release` (15 тестов) | < 1 сек |
| `cargo run -- check-grad` | < 1 сек |
| XOR full pipeline | ~10 сек (большая часть — компиляция COBOL) |
| MNIST prepare (full) | ~3 сек |
| MNIST train, 1 эпоха | ~2.3 сек |
| MNIST train, 20 эпох | ~27 сек |
| COBOL inference, 200 test | ~10 сек |
| COBOL inference, 10 000 test | **~16 минут** |

COBOL inference — узкое место по wall-time. Это сознательно не оптимизировано: `COMP-2` арифметика, single-thread, нет SIMD. Подходит для демонстрации, не для production.
