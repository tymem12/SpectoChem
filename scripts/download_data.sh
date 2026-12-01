#!/usr/bin/env bash
set -euo pipefail

# Resolve repository root regardless of current working directory
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${REPO_ROOT}/data/datasets/TMQM_SPECTO/raw"
BLOCKS_DIR="${RAW_DIR}/tmc_blocks"

mkdir -p "${RAW_DIR}" "${BLOCKS_DIR}"

download_file() {
    local url="$1"
    local dest="$2"

    if [[ -f "${dest}" ]]; then
        echo "[INFO] File already exists, skipping download: ${dest}"
        return 0
    fi

    echo "[INFO] Downloading ${url} -> ${dest}"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --progress-bar "${url}" -o "${dest}"
    elif command -v wget >/dev/null 2>&1; then
        wget -O "${dest}" "${url}"
    else
        echo "[ERROR] Neither 'curl' nor 'wget' is installed. Please install one and retry." >&2
        exit 1
    fi
}

# -----------------------------------------------------------------------------
# 1. Download tmQMg* spectroscopic data (tmqmg_star.csv)
# Source: https://github.com/uiocompcat/tmQMg_star/blob/main/tmQMg*.csv
# -----------------------------------------------------------------------------
TMQMG_STAR_URL="https://raw.githubusercontent.com/uiocompcat/tmQMg_star/main/tmQMg%2A.csv"
TMQMG_STAR_PATH="${RAW_DIR}/tmqmg_star.csv"

download_file "${TMQMG_STAR_URL}" "${TMQMG_STAR_PATH}"

# -----------------------------------------------------------------------------
# 2. Download raw tmQM geometry (.xyz) and property/metadata files
# -----------------------------------------------------------------------------
# TMQM_RAW_DIR="${RAW_DIR}/tmqm_raw"
# mkdir -p "${TMQM_RAW_DIR}"
# download_file "<TMQM_XYZ_URL>" "${TMQM_RAW_DIR}/tmQM_X.xyz"
# download_file "<TMQM_PROPS_URL>" "${TMQM_RAW_DIR}/tmQM_y.csv"

# -----------------------------------------------------------------------------
# 3. Merge tmQM .xyz geometries with metadata/properties -> tmqm_all.csv
# -----------------------------------------------------------------------------
echo "[INFO] Running scripts/merge_tmqm_all.py..."
python "${REPO_ROOT}/scripts/merge_tmqm_all.py"

# -----------------------------------------------------------------------------
# 4. Split transition metal complexes into 3d / 4d / 5d blocks
# Outputs: ${BLOCKS_DIR}/{3d,4d,5d}.csv
# -----------------------------------------------------------------------------
echo "[INFO] Running scripts/split_tmc_blocks.py..."
python "${REPO_ROOT}/scripts/split_tmc_blocks.py"

echo "[DONE] Raw dataset preparation complete."
