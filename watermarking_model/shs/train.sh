#!/bin/bash
# Train RT-SW.
#
#   ./shs/train.sh                                        # config/train.yaml
#   TRAIN_CFG=config/train_legacy_complex.yaml ./shs/train.sh
#
# With wandb.enabled: true in the train config, run `wandb login` once first.
set -euo pipefail

cd "$(dirname "$0")/.."

PY="${PY:-python}"
TRAIN_CFG="${TRAIN_CFG:-config/train.yaml}"

$PY train.py \
    -p config/process.yaml \
    -m config/model.yaml \
    -t "$TRAIN_CFG"
