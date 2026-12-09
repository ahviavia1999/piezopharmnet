#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DEVICE="${DEVICE:-auto}"
WORKERS="${WORKERS:-8}"
CPU_THREADS="${CPU_THREADS:-4}"

mkdir -p outputs data/cache/csd_main data/cache/cod_external

echo "=== [1/4] Running Unit & Smoke Verification Suite ==="
python -m unittest discover -s tests -p "test_*.py" -v

echo "=== [2/4] Extracting Stereo-2D + 3D Conformer Multipole Feature Caches ==="
if [ ! -f data/cache/csd_main/cache_manifest.json ]; then
    python -u src/features.py \
        --entities data/annotations/csd_main_annotated.csv \
        --output data/cache/csd_main \
        --workers "$WORKERS"
fi

if [ -f data/annotations/cod_external_annotated.csv ] && [ ! -f data/cache/cod_external/cache_manifest.json ]; then
    python -u src/features.py \
        --entities data/annotations/cod_external_annotated.csv \
        --output data/cache/cod_external \
        --workers "$WORKERS"
fi

echo "=== [3/4] Training PiezoPharmNet (3 Seeds) ==="
COD_ARG=()
if [ -f data/cache/cod_external/cache_manifest.json ]; then
    COD_ARG=(--cod-cache data/cache/cod_external)
fi

for seed in 42 2026 3407; do
    mkdir -p "outputs/runs/full/$seed"
    python -u src/train.py \
        --cache data/cache/csd_main \
        "${COD_ARG[@]}" \
        --variant full \
        --seed "$seed" \
        --device "$DEVICE" \
        --cpu-threads "$CPU_THREADS" \
        --predict-test \
        --output "outputs/runs/full/$seed"
done

echo "=== [4/4] Running Evaluation ==="
python -u src/evaluate.py --runs-dir outputs/runs --output outputs/evaluation_summary.json
echo "Pipeline completed successfully."
