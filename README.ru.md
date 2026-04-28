> [🇬🇧 English](README.md) · 🇷🇺 Русский

# cobru_ai

> Обучаемая нейросеть на двух языках — где **Rust обучает**, **COBOL делает инференс**, и обе стороны выполняют реальную математическую работу.

## TL;DR

```bash
git clone <url> cobru_ai && cd cobru_ai
bash scripts/run_xor.sh      # XOR end-to-end за ~10 секунд
bash scripts/run_mnist.sh    # MNIST → ~97.5 % test accuracy за ~17 минут
```

## Что это и зачем

`cobru_ai` — учебный проект, в котором:

- **Rust** реализует ядро обучения: матричные операции вручную (без `ndarray`/`tch`/etc.), обратное распространение ошибки вручную, оптимизаторы SGD и Adam.
- **COBOL** делает препроцессинг данных и инференс: парсит сырые файлы, считает forward pass на `COMP-2` арифметике, генерирует отчёты через REPORT SECTION.
- Между языками нет ни FFI, ни pipes — только **бинарные файлы** с magic `"CRAI"` и версией формата.

Цель — глубокое понимание архитектуры нейросетей через нестандартные ограничения. Не SOTA, не production, но **обе стороны делают реальную работу** на двух разных задачах:

| Задача | Архитектура | Loss | Optimizer | Test accuracy |
|---|---|---|---|---|
| XOR | 2 → 4 → 1 (sigmoid) | MSE | SGD | 100 % |
| MNIST | 784 → 128 → 10 (sigmoid + softmax) | Cross-entropy | Adam | **97.59 % (Rust) / 97.58 % (COBOL)** |

## Документация

Подробная документация в папке [`readme/ru/`](readme/ru/) (English version в [`readme/en/`](readme/en/)):

- 📖 [**О проекте**](readme/ru/01-about.md) — что это, зачем, характеристики, чего НЕТ
- 🏗️ [**Архитектура**](readme/ru/02-architecture.md) — пайплайн, форматы файлов, backprop в одной картинке
- 🚀 [**Гайд по использованию**](readme/ru/03-usage.md) — установка, все CLI-команды, сценарии, отладка

Дополнительно в корне:

- [`CLAUDE.md`](CLAUDE.md) — техническая память проекта: журнал реализации и журнал изменений (главный документ для maintainer'ов)
- [`ROADMAP.md`](ROADMAP.md) — план развития с критериями готовности

## Что вам понадобится

- Rust 1.80+ (`rustup install stable`)
- GnuCOBOL 3.x (`brew install gnu-cobol` / `apt install gnucobol`)
- bash, curl, gunzip

Подробнее в [`readme/ru/03-usage.md`](readme/ru/03-usage.md).

## Лицензия

Учебный проект. Используйте свободно с указанием авторства.
