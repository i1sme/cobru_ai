#!/usr/bin/env bash
# Download MNIST idx files into data/raw/mnist/ and decompress them.
# Idempotent: skips files that already exist (decompressed).
#
# Source: PyTorch's S3 mirror (yann.lecun.com/exdb/mnist/ is often unreachable).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RAW_DIR="${PROJECT_ROOT}/data/raw/mnist"

mkdir -p "${RAW_DIR}"
cd "${RAW_DIR}"

BASE_URL="https://ossci-datasets.s3.amazonaws.com/mnist"

# Parallel arrays (macOS bash 3.2 has no associative arrays).
FILES=(
    "train-images-idx3-ubyte"
    "train-labels-idx1-ubyte"
    "t10k-images-idx3-ubyte"
    "t10k-labels-idx1-ubyte"
)
SIZES=(
    47040016
    60008
    7840016
    10008
)

for i in "${!FILES[@]}"; do
    name="${FILES[${i}]}"
    expected_size="${SIZES[${i}]}"

    if [[ -f "${name}" ]]; then
        actual_size=$(stat -f%z "${name}" 2>/dev/null || stat -c%s "${name}")
        if [[ "${actual_size}" -eq "${expected_size}" ]]; then
            echo "[ok]   ${name} (${actual_size} bytes)"
            continue
        else
            echo "[warn] ${name} exists but size ${actual_size} != ${expected_size} — re-fetching"
            rm -f "${name}"
        fi
    fi

    echo "[get]  ${name}.gz"
    curl -sSL -o "${name}.gz" "${BASE_URL}/${name}.gz"
    gunzip -f "${name}.gz"

    actual_size=$(stat -f%z "${name}" 2>/dev/null || stat -c%s "${name}")
    if [[ "${actual_size}" -ne "${expected_size}" ]]; then
        echo "[FAIL] ${name}: got ${actual_size} bytes, expected ${expected_size}" >&2
        exit 1
    fi
    echo "[ok]   ${name} (${actual_size} bytes)"
done

echo
echo "MNIST raw files ready at ${RAW_DIR}"
