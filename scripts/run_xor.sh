#!/usr/bin/env bash
# End-to-end XOR pipeline: COBOL preprocessor → Rust train → COBOL inference.
# Exits non-zero if any stage fails or if the final report does not contain
# "ALL TESTS PASSED".

set -euo pipefail

# Resolve project root from this script's location.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

DATA_DIR="${PROJECT_ROOT}/data"
RESULTS_DIR="${PROJECT_ROOT}/results"
LOGS_DIR="${PROJECT_ROOT}/logs"

# Stage 0: clean artefacts so we exercise the full pipeline from scratch.
rm -f "${DATA_DIR}/processed_data.bin" \
      "${DATA_DIR}/weights.bin" \
      "${RESULTS_DIR}/report.txt" \
      "${LOGS_DIR}/training_log.txt"

mkdir -p "${DATA_DIR}" "${RESULTS_DIR}" "${LOGS_DIR}"

# Stage 1: compile COBOL programs (relative paths inside .cob assume cobol/).
echo "[1/5] Compiling COBOL programs..."
( cd "${PROJECT_ROOT}/cobol" \
    && cobc -x -o preprocessor    preprocessor.cob \
    && cobc -x -o inference_xor   inference_xor.cob )

# Stage 2: run COBOL preprocessor — produces data/processed_data.bin.
echo "[2/5] Running preprocessor..."
( cd "${PROJECT_ROOT}/cobol" && ./preprocessor )

# Stage 3: Rust training — reads processed_data.bin, writes weights.bin.
echo "[3/5] Training (Rust)..."
( cd "${PROJECT_ROOT}/rust" && cargo run --release --quiet -- train )

# Stage 4: COBOL XOR inference (regression mode) — reads weights.bin, writes report.txt.
echo "[4/5] Running inference (XOR regressor)..."
( cd "${PROJECT_ROOT}/cobol" && ./inference_xor )

# Stage 5: verify final report.
echo "[5/5] Verifying report..."
REPORT="${RESULTS_DIR}/report.txt"
if [[ ! -f "${REPORT}" ]]; then
    echo "FAIL: ${REPORT} was not produced" >&2
    exit 1
fi

if grep -q "ALL TESTS PASSED" "${REPORT}"; then
    echo
    cat "${REPORT}"
    echo
    echo "OK — pipeline succeeded."
    exit 0
else
    echo "FAIL: report does not contain 'ALL TESTS PASSED'" >&2
    cat "${REPORT}" >&2
    exit 1
fi
