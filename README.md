# Real-Time Speech Watermarking for Live Voice Communication: Synthetic Speech Provenance and Post-Hoc Recording Attribution

Real-Time Speech Watermarking (RT-SW). The encoder predicts each 0.51 s chunk
of the watermark from 2.05 s of earlier speech and finishes before the chunk
starts, so it can run on live audio; the baselines it is compared against all
read the whole utterance offline.

## Model

The default model is `watermarking_model/checkpoints/rtsw_linmag_0msgate_hold7_ep13.pth.tar`
with `watermarking_model/config/train.yaml`:

- **Linear-magnitude decoder.** The decoder reads `sqrt(Re^2 + Im^2 + eps^2)`
  of the STFT (one channel), which is invariant to polarity.
- **0 ms causal RMS gate.** The predicted watermark is gated by a first-order
  energy envelope of the host signal (time constant 8 ms). The gate at sample
  `n` depends on samples `0..n` only, so the live path buffers no audio.
- **Causal multi-RIR telephony layer.** During training the watermarked signal
  passes through a room impulse response applied causally (drawn per item from
  2,000 simulated RIRs of OpenSLR SLR28), a random delay of 0–159 samples,
  white noise at 20–25 dB SNR and a 300–3400 Hz band-pass. Evaluation uses a
  disjoint set of 325 measured RIRs (`watermarking_model/config/rirs/`).
- 10-bit payload, 16 kHz, 486,958 encoder parameters.

The earlier model `checkpoints/rtsw_ep20.pth.tar` (complex-STFT decoder input,
Silero VAD gate on 32 ms packets, a single RIR applied as a centred
convolution) remains loadable with `config/train_legacy_complex.yaml`; its
scores and tables are in `watermarking_model/results/legacy_complex/`.

## Results

Four corpora: LibriSpeech dev-clean, LJSpeech, HiFi-GAN re-synthesis and F5-TTS
cross-speaker cloning. Each cell is **bit accuracy % / AUC / TPR at exactly 1%
FPR**, the mean of the four per-corpus values. RT-SW is the only streaming
method; AudioSeal, WavMark, Timbre and SilentCipher embed offline.

Telephony channels, random delay and codecs (`--suite causal`):

| Distortion | RT-SW (ours) | AudioSeal | WavMark | Timbre | SilentCipher |
| --- | --- | --- | --- | --- | --- |
| No distortion | 97.4 / 0.990 / 0.931 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 100.0 / 0.999 / 1.000 | 99.8 / 0.998 / 0.997 |
| Phone, causal VOiCES RIR | 81.3 / 0.891 / 0.482 | 46.9 / 0.432 / 0.003 | 50.0 / 0.500 / 0.010 | 78.2 / 0.909 / 0.303 | 50.0 / 0.500 / 0.009 |
| Phone, held-out causal RIRs | 84.0 / 0.914 / 0.551 | 55.7 / 0.608 / 0.095 | 50.0 / 0.500 / 0.010 | 77.9 / 0.898 / 0.318 | 50.0 / 0.497 / 0.009 |
| Phone, causal VOiCES RIR + random delay | 81.2 / 0.891 / 0.479 | 50.8 / 0.525 / 0.012 | 50.0 / 0.500 / 0.010 | 78.2 / 0.910 / 0.307 | 50.0 / 0.497 / 0.008 |
| Phone, held-out causal RIRs + random delay | 83.9 / 0.909 / 0.543 | 51.4 / 0.536 / 0.022 | 50.0 / 0.500 / 0.010 | 77.7 / 0.897 / 0.315 | 50.0 / 0.498 / 0.009 |
| Phone, non-causal RIR | 81.2 / 0.892 / 0.481 | 53.5 / 0.582 / 0.019 | 50.0 / 0.500 / 0.010 | 78.0 / 0.908 / 0.300 | 50.0 / 0.501 / 0.009 |
| Random delay (< 10 ms) | 97.4 / 0.990 / 0.931 | 63.6 / 0.734 / 0.209 | 100.0 / 1.000 / 1.000 | 100.0 / 0.999 / 1.000 | 98.2 / 0.984 / 0.968 |
| Opus 12 kbps narrow-band | 86.6 / 0.925 / 0.636 | 80.9 / 0.972 / 0.648 | 73.8 / 0.785 / 0.575 | 99.9 / 1.000 / 0.999 | 53.9 / 0.565 / 0.127 |
| G.711 mu-law | 96.4 / 0.982 / 0.902 | 100.0 / 1.000 / 1.000 | 99.9 / 1.000 / 1.000 | 100.0 / 0.999 / 1.000 | 67.8 / 0.714 / 0.429 |
| White Gaussian noise, 10 dB | 50.8 / 0.517 / 0.014 | 78.8 / 0.941 / 0.549 | 50.0 / 0.500 / 0.011 | 87.4 / 0.954 / 0.626 | 50.0 / 0.502 / 0.009 |

Standard distortions (`--suite dl`), plus pink noise and speech mix from `--suite paper`:

| Distortion | RT-SW (ours) | AudioSeal | WavMark | Timbre | SilentCipher |
| --- | --- | --- | --- | --- | --- |
| No distortion | 97.4 / 0.990 / 0.940 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 100.0 / 0.999 / 1.000 | 99.8 / 0.998 / 0.997 |
| Resample 8 kHz | 96.2 / 0.982 / 0.907 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 84.3 / 0.857 / 0.718 |
| Median filter | 95.5 / 0.981 / 0.889 | 100.0 / 1.000 / 1.000 | 99.9 / 1.000 / 0.999 | 100.0 / 0.999 / 1.000 | 98.1 / 0.983 / 0.968 |
| Low-pass 4 kHz | 96.3 / 0.983 / 0.912 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 88.3 / 0.893 / 0.791 |
| High-pass 500 Hz | 96.1 / 0.980 / 0.904 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 96.4 / 0.968 / 0.938 |
| Re-encode | 97.4 / 0.990 / 0.940 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 100.0 / 0.999 / 1.000 | 99.8 / 0.998 / 0.996 |
| Compression (MP3) | 97.2 / 0.989 / 0.933 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 100.0 / 1.000 / 1.000 | 99.7 / 0.998 / 0.996 |
| Noise suppression | 96.2 / 0.980 / 0.909 | 99.8 / 1.000 / 0.999 | 97.8 / 0.981 / 0.962 | 99.8 / 0.998 / 0.996 | 87.0 / 0.894 / 0.790 |
| Speech mix, -15 dB | 96.7 / 0.990 / 0.909 | 100.0 / 1.000 / 1.000 | 99.9 / 0.999 / 0.998 | 100.0 / 0.999 / 1.000 | 94.8 / 0.953 / 0.908 |
| Pink noise, 20 dB | 93.1 / 0.972 / 0.806 | 97.1 / 0.999 / 0.986 | 80.2 / 0.832 / 0.667 | 100.0 / 0.999 / 1.000 | 50.2 / 0.507 / 0.016 |
| White Gaussian noise, 10 dB | 50.8 / 0.518 / 0.016 | 78.9 / 0.942 / 0.550 | 50.0 / 0.500 / 0.011 | 87.4 / 0.955 / 0.642 | 50.1 / 0.506 / 0.010 |

The decision threshold is calibrated per method and per suite, so the TPR of a
row that appears in two suites can differ slightly between the tables.

Clips: all clips of the four corpora that are long enough for RT-SW (2,303 /
2,700 / 2,000 / 1,624 for LibriSpeech dev-clean / LJSpeech / HiFi-GAN /
F5-TTS), minus the few a method fails on: 8,578–8,627 per method in the `dl`
and `causal` suites and 8,177 in the `paper` suite (which needs slightly longer
clips). The exception is WavMark
in the `causal` suite, which is scored on the first 500 clips of each corpus
(2,000 in total).

Imperceptibility (mean of the four corpora):

| | RT-SW (ours) | AudioSeal | WavMark | Timbre | SilentCipher |
| --- | --- | --- | --- | --- | --- |
| SNR (dB) | 33.11 | 27.26 | 36.61 | 27.47 | 49.01 |
| PESQ | 3.776 | 4.426 | 4.154 | 3.697 | 4.590 |
| Payload (bits) | 10 | 16 | 16 | 10 | 40 |

On the telephony rows RT-SW has the highest bit accuracy and the highest TPR
at 1% FPR; Timbre has the higher AUC on the VOiCES-RIR and non-causal rows,
RT-SW on the held-out-RIR rows. Without distortion and under the standard
distortions the offline methods decode nearly all bits and RT-SW 95–98%. RT-SW
does not survive white noise at 10 dB SNR, and Timbre is more robust to Opus
at 12 kbps.

Naming of the noise rows: `gaussian_noise_20` is **white Gaussian noise at
10 dB SNR** (the `ratio` argument of `distortion.white_noise` is 20 and the
SNR is `ratio / 2` dB); `pink_noise` is **pink noise at 20 dB SNR**.

All tables, with pooled values, standard deviations and 95% confidence
intervals: `watermarking_model/results/evals/` (`summary_tables.md`, and a
workbook and LaTeX tables per suite in `dl/`, `paper/`, `causal/`).

### Streaming latency

`watermarking_model/results/latency/latency_linmag_hold7_ep13.json`, measured
on an idle machine (Intel Core Ultra 9 285K, NVIDIA RTX PRO 6000 Blackwell,
PyTorch 2.7.1) with `benchmark_latency.py`:

| Quantity | Value |
| --- | --- |
| Audio buffered by the live path | 0 samples (0.00 ms) |
| Live path per sample (gate + add) | 0.0002 ms (sample period 0.0625 ms) |
| Chunk prediction, GPU | 0.61 ms mean, 0.61 ms p99 |
| Chunk prediction, CPU, 4 threads | 62.2 ms mean, 66.7 ms p99 |
| Chunk prediction, CPU, 1 thread | 219.3 ms mean, 228.4 ms p99 |
| Compute deadline per 0.51 s chunk | 489.9 ms |
| Streaming vs. offline output, max. abs. difference | 1.96e-8 (GPU), 1.12e-8 (CPU) |
| First watermarked sample after stream start | 2.53 s |

The watermark for a chunk is predicted from past audio only and has to be
ready before the chunk starts; the live path only gates and adds it.

### Ablations

LibriSpeech dev-clean, 2,287 clips; cells as above. Each ablation is trained
from scratch with `config/train.yaml` and one change.

| | Full model | No telephony layer | No frequency repetition |
| --- | --- | --- | --- |
| No distortion | 97.0 / 0.985 / 0.916 | 97.1 / 0.980 / 0.922 | 96.9 / 0.988 / 0.911 |
| Low-pass 4 kHz | 95.8 / 0.975 / 0.884 | 72.0 / 0.770 / 0.313 | 96.9 / 0.984 / 0.916 |
| High-pass 500 Hz | 95.5 / 0.973 / 0.881 | 95.5 / 0.981 / 0.867 | 97.2 / 0.988 / 0.919 |
| Phone, causal VOiCES RIR | 82.3 / 0.895 / 0.509 | 49.8 / 0.492 / 0.008 | 82.0 / 0.896 / 0.487 |
| Phone, held-out causal RIRs | 85.2 / 0.916 / 0.580 | 50.3 / 0.498 / 0.010 | 84.5 / 0.908 / 0.565 |
| Opus 12 kbps narrow-band | 86.0 / 0.912 / 0.629 | 49.7 / 0.488 / 0.007 | 88.3 / 0.931 / 0.674 |
| SNR (dB) | 32.40 | 41.37 | 32.98 |
| PESQ | 3.769 | 4.261 | 3.852 |

Without the telephony layer the model does not decode through any telephony
channel; with the same loss-weight schedule it also converges to a 9 dB higher
SNR, so the two columns are not matched in watermark energy. Without frequency
repetition all rows are within about 2 points of the full model. The
no-frequency-repetition model was trained with `RTSW_SEED=2023`; a run with the
default seed (2022) did not converge. Each configuration was trained once.

## Install

```bash
conda create -n rtsw python=3.11 && conda activate rtsw
pip install -r watermarking_model/requirements.txt
```

Needs a CUDA GPU and `ffmpeg` on `PATH`.

## Data

```bash
bash scripts/download_data.sh ./data    # LibriSpeech, LJSpeech, SLR28 RIRs; ~35 GB
```

LJSpeech is evaluated on a fixed subset of 2,700 utterances
(`watermarking_model/config/ljspeech_subset.txt`); the script converts only
those.

Two synthetic corpora are used for evaluation only. Each takes a GPU and extra
dependencies, and both are optional:

```bash
pip install speechbrain
python scripts/make_resynth_hifigan.py --librispeech data/LibriSpeech_wav \
    --out data/resynth_hifigan_wav                        # ~7 min

pip install f5-tts
python scripts/make_clone_xspeaker.py --librispeech data/LibriSpeech_wav \
    --transcripts data/LibriSpeech --out data/clone_xspeaker_wav   # ~5.5 h
```

`resynth_hifigan` is vocoder analysis–resynthesis: the mel is measured from the
real recording, only the waveform is neural. `clone_xspeaker` is fully
synthetic cross-speaker voice cloning.

Paths are set through the environment: `DATA_ROOT` is the directory holding
the corpora (default `<repo>/data`), `RTSW_<Corpus>` overrides one corpus
(e.g. `RTSW_LJSpeech=/path/to/ljspeech_16k`; for LibriSpeech dev-clean,
`env "RTSW_LibriSpeech-dev=/path" python ...`), and `RTSW_RIR_ROOT` is the
unpacked SLR28 archive (default `$DATA_ROOT/RIRS_NOISES`).

## Train

`config/train.yaml` expects LibriSpeech at `../data/LibriSpeech_wav` and SLR28
at `../data/RIRS_NOISES`, relative to `watermarking_model/`; edit
`path.raw_path` and `optimize.rir_root` otherwise.

```bash
cd watermarking_model
wandb login                       # once; or set wandb.enabled: false
python train.py -p config/process.yaml -m config/model.yaml -t config/train.yaml
```

13 epochs, about 8.5 h on the GPU named above (about 42 GB of GPU memory at
batch size 8). Checkpoints are written to `results/ckpt/pth/` after every epoch.
`RTSW_SEED` sets the random seed (default 2022). The loss-weight schedule is
described at the top of `config/train.yaml`.

The legacy model is trained with `-t config/train_legacy_complex.yaml`.

## Evaluate

```bash
bash scripts/run_evaluation.sh                        # RT-SW, all three suites
METHODS="RTSW AudioSeal WavMark" bash scripts/run_evaluation.sh
SUITES="causal" JOBS=4 bash scripts/run_evaluation.sh
```

The suites are `dl` (standard distortions), `paper` (distortions of the
AudioSeal, Timbre and SilentCipher papers, and pink noise) and `causal`
(causal telephony channels with the VOiCES RIR and with held-out measured
RIRs, random delay, Opus and G.711). The script writes per-utterance scores to
`results/detect*/` and `results/imp/`, then an Excel workbook (with standard
deviations and 95% confidence intervals) and LaTeX tables per suite to
`results/evals/<suite>/`. Runs write a checkpoint every 50 clips and resume
from it.

The per-utterance scores of all methods are included in the repository, so the
tables can be rebuilt without re-running the evaluation:

```bash
cd watermarking_model
python detect_report.py --in results/detect_causal --imp results/imp --out results/evals/causal
python detect_report.py --in results/detect        --imp results/imp --out results/evals/dl
python detect_report.py --in results/detect_paper  --imp results/imp --out results/evals/paper \
    --extra_rows pink_noise
python summarize_report.py --in results/detect_causal     # Markdown: mean and pooled
```

Bit accuracy of one checkpoint on a few hundred clips:

```bash
cd watermarking_model
export DATA_ROOT=../data RTSW_RIR_ROOT=../data/RIRS_NOISES RTSW_TEST_RIR_LIST=config/rirs/test_real.txt
python evaluate.py --ckpt checkpoints/rtsw_linmag_0msgate_hold7_ep13.pth.tar --n_items 200
python evaluate.py --ckpt checkpoints/rtsw_ep20.pth.tar -t config/train_legacy_complex.yaml --n_items 200
```

### Latency benchmark

```bash
cd watermarking_model
python benchmark_latency.py --devices cuda cpu --wav /path/to/clip_16k.wav \
    --out results/latency/latency.json
```

The script runs the encoder as a stream (chunk prediction in the background,
gate and addition sample by sample), checks that the streamed output equals
the offline output, and times both paths. Without `--wav` it uses the first
LibriSpeech dev clip of at least 8 s.

### Ablations

```bash
cd watermarking_model
./shs/train_ablation.sh no_telephony                     # config/train_abl_no_telephony.yaml
RTSW_SEED=2023 ./shs/train_ablation.sh no_freq_repeat    # config/train_abl_no_freq_repeat.yaml
python ablation_table.py --runs "full=results" \
    "no telephony=results/abl/no_telephony" "no freq. repetition=results/abl/no_freq_repeat"
```

Each script trains the ablation and scores its final checkpoint on LibriSpeech
dev-clean. The scores of the two ablation runs reported above are in
`results/abl/`.

## How it is measured

Per clip and per distortion, a **positive** is `decode(distort(embed(x)))`
scored against the embedded message, and a **negative** is `decode(distort(x))`
on the same clip, unwatermarked, scored against an independent random message.
The statistic is the bit-match count, so methods with different payloads
(10–40 bits) are scored the same way.

TPR and FPR are reported at one threshold per method and suite, calibrated on
that method's pooled negatives for a **1% false-positive rate**. The statistic
is an integer, so a deterministic threshold cannot attain 1% exactly and the
attainable rates depend on the payload size; a randomised decision at the
boundary attains it exactly. Both variants are written; the tables above use
the exact one (`distortion_comparison_exact1pct.tex`).

The methods are scored on the same clips in the same shuffled order, with the
same RIR and delay draws per clip; a clip is dropped for a method only if that
method fails on it (clip counts are given under Results). Evaluation runs at
batch size 1, so no clip is zero-padded.

## Baselines (optional)

Comparing against AudioSeal, WavMark, Timbre and SilentCipher needs their
packages, weights, and a wrapper module `methods.py` exposing
`embed(x, rng)` / `decode(x, msg)` per method. Set `BASELINES_DIR` to the
directory holding it. RT-SW alone needs none of this.

## Layout

```
scripts/            data download, synthetic-corpus generation, evaluation driver
watermarking_model/
  train.py              training entry point
  evaluate.py           bit accuracy for one checkpoint
  detect_eval.py        per-utterance detection scores  (--suite dl|paper|causal)
  imperceptibility.py   SNR and PESQ
  detect_report.py      scores -> Excel + LaTeX
  summarize_report.py   scores -> Markdown tables (mean and pooled)
  merge_tables.py       dl and paper suites in one LaTeX table
  benchmark_latency.py  streaming implementation and latency measurement
  ablation_table.py     ablation comparison on one corpus
  config/               train.yaml (default), train_legacy_complex.yaml,
                        train_abl_*.yaml, rirs/ (train / test RIR manifests)
  model/ dataset/ distortions/ utils/ shs/
  checkpoints/          the released models
  results/              per-utterance scores, tables, latency, ablations
```

Base model architecture: fork of [TimbreWatermarking](https://github.com/TimbreWatermarking/TimbreWatermarking) (NDSS 2024).

## License

See `LICENSE`.
