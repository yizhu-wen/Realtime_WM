#!/bin/bash
# Train one ablation and score its final checkpoint on LibriSpeech-dev.
#
#   ./shs/train_ablation.sh no_telephony
#   RTSW_SEED=2023 ./shs/train_ablation.sh no_freq_repeat
#
# Uses config/train_abl_<name>.yaml and writes per-utterance scores to
# results/abl/<name>/{imp,detect,detect_causal}/RTSW_LibriSpeech-dev.npz.
# Compare with the default model using ablation_table.py.
#
#   PY              python interpreter             (default: python)
#   DATA_ROOT       corpora root                   (default: ../data)
#   RTSW_RIR_ROOT   unpacked SLR28 archive         (default: $DATA_ROOT/RIRS_NOISES)
set -euo pipefail
cd "$(dirname "$0")/.."

name="${1:?usage: train_ablation.sh <no_telephony|no_freq_repeat>}"
PY="${PY:-python}"
CFG="config/train_abl_${name}.yaml"
export DATA_ROOT="${DATA_ROOT:-$(pwd)/../data}"
export RTSW_RIR_ROOT="${RTSW_RIR_ROOT:-$DATA_ROOT/RIRS_NOISES}"
export RTSW_TEST_RIR_LIST="${RTSW_TEST_RIR_LIST:-config/rirs/test_real.txt}"

$PY train.py -p config/process.yaml -m config/model.yaml -t "$CFG"

CKPT_DIR=$($PY -c "import yaml,os;print(os.path.join(yaml.safe_load(open('$CFG'))['path']['ckpt'],'pth'))")
CKPT=$(ls -t "$CKPT_DIR"/none-conv2_*.pth.tar | head -1)
out="results/abl/$name"
mkdir -p "$out/imp" "$out/detect" "$out/detect_causal"
$PY imperceptibility.py --method RTSW --ckpt "$CKPT" --train_config "$CFG" \
    --dataset LibriSpeech-dev --out "$out/imp/RTSW_LibriSpeech-dev.npz"
for suite in dl causal; do
  dir="$out/detect"; [ "$suite" = causal ] && dir="$out/detect_causal"
  $PY detect_eval.py --method RTSW --ckpt "$CKPT" --train_config "$CFG" \
      --dataset LibriSpeech-dev --suite "$suite" --out "$dir/RTSW_LibriSpeech-dev.npz"
done
$PY ablation_table.py --runs "full=results" "$name=$out"
