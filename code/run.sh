#!/usr/bin/env bash
# Run from code/ or pass absolute paths. Additional CLI options are forwarded.
set -euo pipefail
cd "$(dirname "$0")"
exec "${PYTHON:-python}" main.py --config "${CONFIG:-configs/paper_protocol.yaml}" \
  --data_root "${DATA_ROOT:-./data}" --seed "${SEED:-0}" "$@"
