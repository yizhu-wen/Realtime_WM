#!/usr/bin/env bash
# Evaluate one or more methods over the four corpora, then build the tables.
#
#   bash scripts/run_evaluation.sh                 # RT-SW only, all three suites
#   METHODS="RTSW AudioSeal" bash scripts/run_evaluation.sh
#   SUITES="dl" JOBS=4 bash scripts/run_evaluation.sh
#
# Environment:
#   PY            python interpreter           (default: python)
#   CKPT          RT-SW checkpoint             (default: the 0 ms causal model)
#   TRAIN_CFG     train config of CKPT         (default: config/train.yaml)
#   METHODS       RTSW AudioSeal WavMark Timbre SilentCipher   (default: RTSW)
#   CORPORA       corpora to score             (default: all four)
#   SUITES        dl paper causal              (default: all three)
#   JOBS          parallel scoring processes   (default: 3)
#   DATA_ROOT     corpora root                 (default: <repo>/data)
#   RTSW_RIR_ROOT unpacked SLR28 archive, for the causal suite
#                                              (default: $DATA_ROOT/RIRS_NOISES)
#   BASELINES_DIR directory holding methods.py for the baseline methods
#
# Runs are resumable: each writes a checkpoint every 50 clips and continues
# from it when restarted.
set -euo pipefail
cd "$(dirname "$0")/../watermarking_model"

PY="${PY:-python}"
CKPT="${CKPT:-checkpoints/rtsw_linmag_0msgate_hold7_ep13.pth.tar}"
TRAIN_CFG="${TRAIN_CFG:-config/train.yaml}"
METHODS="${METHODS:-RTSW}"
CORPORA="${CORPORA:-LibriSpeech-dev LJSpeech clone_xspeaker resynth_hifigan}"
SUITES="${SUITES:-dl paper causal}"
JOBS="${JOBS:-3}"
export DATA_ROOT="${DATA_ROOT:-$(pwd)/../data}"
export RTSW_RIR_ROOT="${RTSW_RIR_ROOT:-$DATA_ROOT/RIRS_NOISES}"
export RTSW_TEST_RIR_LIST="${RTSW_TEST_RIR_LIST:-config/rirs/test_real.txt}"

suite_dir () {   # suite -> raw-score directory
  case "$1" in
    dl)     echo results/detect ;;
    paper)  echo results/detect_paper ;;
    causal) echo results/detect_causal ;;
    *)      echo "unknown suite $1" >&2; exit 1 ;;
  esac
}

run_one () {   # method corpus suite
  local m=$1 c=$2 s=$3
  local dir; dir=$(suite_dir "$s")
  mkdir -p "$dir" results/log
  local out="$dir/${m}_${c}.npz"
  local extra=""; [ "$m" = RTSW ] && extra="--ckpt $CKPT --train_config $TRAIN_CFG"
  echo "[$s] $m / $c"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PY detect_eval.py --method "$m" $extra --dataset "$c" --suite "$s" \
        --out "$out" >> "results/log/${s}_${m}_${c}.log" 2>&1
}
export -f run_one suite_dir; export PY CKPT TRAIN_CFG

for s in $SUITES; do
  for m in $METHODS; do
    for c in $CORPORA; do echo "$m $c $s"; done
  done
done | xargs -P "$JOBS" -n 3 bash -c 'run_one "$@"' _

# imperceptibility (SNR / PESQ): one encoder pass per clip
for m in $METHODS; do
  for c in $CORPORA; do
    mkdir -p results/imp
    extra=""; [ "$m" = RTSW ] && extra="--ckpt $CKPT --train_config $TRAIN_CFG"
    $PY imperceptibility.py --method "$m" $extra --dataset "$c" \
        --out "results/imp/${m}_${c}.npz" >> "results/log/imp_${m}_${c}.log" 2>&1 || true
  done
done

echo "building tables"
for s in $SUITES; do
  extra=""; [ "$s" = paper ] && extra="--extra_rows pink_noise"
  $PY detect_report.py --in "$(suite_dir "$s")" --imp results/imp \
      --out "results/evals/$s" $extra
done
case " $SUITES " in
  *" dl "*) case " $SUITES " in *" paper "*) $PY merge_tables.py ;; esac ;;
esac
echo "tables in watermarking_model/results/evals/"
