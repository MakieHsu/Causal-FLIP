#!/usr/bin/env bash
# Use a single checkpoint, seed and persisted split for all three evaluations.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
SEED="${SEED:-0}"
RUN="${RUN:-checkpoints/paper_protocol/seed_$SEED}"
CKPT="${CKPT:-$RUN/checkpoints/model_final.pth}"
SPLIT="${SPLIT:-$(dirname "$(dirname "$CKPT")")/split.json}"
OUT_DIR="${OUT_DIR:-results/seed_$SEED}"
for file in "$CKPT" "$SPLIT"; do
  if [[ ! -f "$file" ]]; then
    echo "Required input missing: $file" >&2
    exit 1
  fi
done
mkdir -p "$OUT_DIR"
shared=(--config "${CONFIG:-configs/paper_protocol.yaml}" --checkpoint "$CKPT"
  --data_root "${DATA_ROOT:-./data}" --split_file "$SPLIT" --seed "$SEED")
editor=(--solver euler --sample_steps 20)
# Optional flags such as --external_entry apply to the two editing evaluations.
"$PYTHON" evaluate_encoder_official.py "${shared[@]}" \
  --out_csv "$OUT_DIR/encoder.csv" --out_json "$OUT_DIR/encoder.json"
"$PYTHON" evaluate_counterfactual.py "${shared[@]}" "${editor[@]}" \
  --num_samples "${NUM_SAMPLES:-2000}" --out_csv "$OUT_DIR/counterfactual.csv" "$@"
"$PYTHON" test_robustness.py "${shared[@]}" "${editor[@]}" --task all \
  --num_samples "${ROBUSTNESS_SAMPLES:-8000}" --out_csv "$OUT_DIR/robustness.csv" "$@"
