#!/usr/bin/env bash
# End-to-end MNIST pipeline:
#   download → prepare → Rust train (Adam + softmax+CE) → COBOL inference → verify accuracy
#
# Defaults to the full 60 000 / 10 000 split. Pass an integer first arg to
# subset (e.g. `bash scripts/run_mnist.sh 1000`).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

SUBSET="${1:-0}"      # 0 = full
EPOCHS="${EPOCHS:-20}"
HIDDEN="${HIDDEN:-128}"
TARGET_ACC="${TARGET_ACC:-95.0}"

DATA_DIR="${PROJECT_ROOT}/data"
RESULTS_DIR="${PROJECT_ROOT}/results"
LOGS_DIR="${PROJECT_ROOT}/logs"
mkdir -p "${DATA_DIR}" "${RESULTS_DIR}" "${LOGS_DIR}"

echo "[1/5] Downloading MNIST (idempotent)..."
bash "${SCRIPT_DIR}/download_mnist.sh"

echo
echo "[2/5] Preparing data (subset=${SUBSET}, 0=full)..."
( cd "${PROJECT_ROOT}/rust" && cargo run --release --quiet -- prepare-mnist "${SUBSET}" )

echo
echo "[3/5] Compiling COBOL inference..."
( cd "${PROJECT_ROOT}/cobol" && cobc -x -o inference inference.cob )

echo
echo "[4/5] Training (Rust, Adam + softmax+CE, ${EPOCHS} epochs, hidden=${HIDDEN})..."
( cd "${PROJECT_ROOT}/rust" && cargo run --release --quiet -- train-mnist "${EPOCHS}" "${HIDDEN}" )

echo
echo "[5/5] COBOL inference (this can take a few minutes for full test set)..."
( cd "${PROJECT_ROOT}/cobol" && ./inference )

echo
echo "================================================="
cat "${RESULTS_DIR}/report.txt"
echo

# Extract overall accuracy from the report and compare against TARGET_ACC.
# (Use awk for portability — BSD sed on macOS lacks \s and requires GNU-style escapes.)
ACC=$(awk -F'=' '/Overall accuracy:/ {
        v = $2
        gsub(/[^0-9.]/, "", v)
        print v
        exit
      }' "${RESULTS_DIR}/report.txt")

if [[ -z "${ACC}" ]]; then
    echo "FAIL: could not parse overall accuracy from report" >&2
    exit 1
fi

echo "Parsed accuracy: ${ACC} %  (target ≥ ${TARGET_ACC} %)"

# Compare floats via awk (portable; bc not always available).
PASS=$(awk -v a="${ACC}" -v t="${TARGET_ACC}" 'BEGIN { print (a + 0 >= t + 0) ? 1 : 0 }')

if [[ "${PASS}" -eq 1 ]]; then
    echo "OK — pipeline succeeded (accuracy ≥ ${TARGET_ACC}%)."
    exit 0
else
    echo "FAIL — accuracy ${ACC}% < target ${TARGET_ACC}%" >&2
    exit 1
fi
