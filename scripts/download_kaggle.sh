#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
DATA_DIR="${ROOT_DIR}/data/raw"

mkdir -p "${DATA_DIR}"

kaggle competitions download -c petfinder-adoption-prediction -p "${DATA_DIR}" --force

for zip_file in "${DATA_DIR}"/*.zip; do
  [ -e "${zip_file}" ] || continue
  unzip -o "${zip_file}" -d "${DATA_DIR}"
done
