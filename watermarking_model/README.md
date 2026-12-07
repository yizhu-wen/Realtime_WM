# Real-time speech watermarking

Streaming neural speech watermarking. An encoder predicts the watermark for
upcoming speech from past speech only and embeds an `n`-bit message; a decoder
recovers it from the watermarked audio after a transmission channel.

Results, data preparation and the evaluation protocol are described in the
[top-level README](../README.md). This file documents the code in this
directory.

Built on the watermarking model from
[TimbreWatermarking](https://github.com/TimbreWatermarking/TimbreWatermarking) (NDSS 2024).

## Models

| Checkpoint | Train config | Description |
| --- | --- | --- |
| `checkpoints/rtsw_linmag_0msgate_hold7_ep13.pth.tar` | `config/train.yaml` (default) | linear-magnitude decoder input, 0 ms causal RMS gate, causal multi-RIR telephony layer |
| `checkpoints/rtsw_ep20.pth.tar` | `config/train_legacy_complex.yaml` | complex-STFT decoder input, Silero VAD gate on 32 ms packets, single RIR applied as a centred convolution |

A checkpoint has to be loaded with its own train config (`-t` /
`--train_config`): the config selects the decoder input, the gate and the
message projection.

## Layout

```
watermarking_model/
├── train.py                    # training entry point
├── evaluate.py                 # bit accuracy of one checkpoint per distortion
├── detect_eval.py              # per-utterance detection scores (--suite dl|paper|causal)
├── imperceptibility.py         # SNR and PESQ per utterance
├── detect_report.py            # scores -> Excel workbook + LaTeX tables
├── summarize_report.py         # scores -> Markdown tables (mean and pooled)
├── merge_tables.py             # dl and paper suites in one LaTeX table
├── benchmark_latency.py        # streaming implementation, latency measurement
├── ablation_table.py           # ablation comparison on one corpus
├── config/
│   ├── process.yaml            # audio + STFT settings
│   ├── model.yaml              # encoder/decoder architecture
│   ├── train.yaml              # default model: paths, loss weights, schedule, wandb
│   ├── train_legacy_complex.yaml
│   ├── train_abl_no_telephony.yaml
│   ├── train_abl_no_freq_repeat.yaml
│   └── rirs/                   # train / test RIR manifests (OpenSLR SLR28)
├── model/
│   ├── conv2_mel_modules.py    # Encoder / Decoder / Discriminator, causal RMS gate
│   ├── blocks.py               # conv + FC building blocks
│   └── loss.py                 # MSE + TF-loudness losses
├── distortions/
│   ├── frequency.py            # differentiable STFT / iSTFT
│   ├── dl.py                   # evaluation distortions, telephony channels, codecs
│   ├── paper_attacks.py        # distortions of the AudioSeal / Timbre / SilentCipher papers
│   └── rir_bank.py             # RIR loading and preparation (causal, trimmed, normalised)
├── dataset/
│   ├── data.py                 # WavDataset + collate_fn
│   ├── sh.sh                   # download LibriSpeech
│   └── move_flac_to_wav.py     # flac -> wav, into the layout below
├── shs/                        # train.sh, train_and_eval.sh, train_ablation.sh
├── utils/                      # optimizer step + checkpoint saving
├── checkpoints/                # released models
└── results/                    # per-utterance scores, tables, latency, ablations
```

## Setup

```bash
conda create -n rtsw python=3.11
conda activate rtsw
# install torch/torchaudio matched to your CUDA version first, then:
pip install -r requirements.txt
```

## Dataset

`bash ../scripts/download_data.sh ../data` downloads LibriSpeech, LJSpeech and
the SLR28 room impulse responses and converts the speech to the layout the
trainer expects (`dataset/sh.sh` is an older LibriSpeech-only alternative that
needs `pydub` and writes to `dataset/LibriSpeech_wav`):

```
LibriSpeech_wav
├── train/    103-1240-0000.wav, ...
├── val/      1272-128104-0000.wav, ...
└── test/     1089-134686-0000.wav, ...
```

Point `path.raw_path` in the train config at this directory and
`optimize.rir_root` (or the `RTSW_RIR_ROOT` environment variable) at the
unpacked SLR28 archive `RIRS_NOISES/`. The RIR split is described in
`config/rirs/README.md`.

Clips shorter than `2s + delay_amt_second + future_amt_second` are filtered out
at dataset construction.

## Training

```bash
python train.py -p config/process.yaml -m config/model.yaml -t config/train.yaml
python train.py -p config/process.yaml -m config/model.yaml -t config/train.yaml \
    --restore_ckpt results/ckpt/pth/<checkpoint>.pth.tar        # resume
```

Each epoch logs train, then validation metrics (`wav_loss`, `msg_loss`,
`tfloudness_loss`, bit accuracy for both decoder branches, SNR, and the two
discriminator losses); a held-out test pass runs once at the end. Checkpoints
are written to `path.ckpt` every `iter.save_circle` epochs and contain the
encoder, decoder, discriminator, and both optimizer states.

Environment variables: `RTSW_SEED` (random seed, default 2022),
`RTSW_NUM_WORKERS` (data-loader workers per split, default 20),
`RTSW_RIR_ROOT` (overrides `optimize.rir_root`).

### Configuration keys

| Config key | Meaning |
| --- | --- |
| `watermark.length` | message length in bits |
| `watermark.delay_amt_second` | hop between successive watermark chunks |
| `watermark.future_amt_second` | lookahead gap between the context and the predicted chunk |
| `watermark.gate_mode` | `silero_vad` (32 ms packets, default), `causal_rms` (sample-wise energy gate) or `none` |
| `watermark.gate_tau_ms`, `gate_thr_lo`, `gate_thr_hi` | time constant and thresholds of the causal RMS gate |
| `watermark.hide_pad_from_decoder` | remove the watermark from the batch padding in the decoder input |
| `watermark.freq_repeat` | tile the message over both halves of the frequency axis (default true) |
| `optimize.decoder_input` | `complex` (default), `linear_mag` or `logmag` |
| `optimize.distortion` | apply the telephony layer before decoding |
| `optimize.rir_mode` | `same` (single VOiCES RIR, centred convolution, default) or `causal` |
| `optimize.rir_train_list`, `rir_root` | manifest of training RIRs and the root of its paths |
| `optimize.random_shift_max` | random delay after the RIR, in samples (exclusive upper bound) |
| `optimize.phone_snr_min`, `phone_snr_max` | noise SNR range of the telephony layer, in dB |
| `optimize.lambda_e / lambda_m / lambda_b / lambda_a` | weights of the waveform, message, loudness and adversarial losses |
| `optimize.pre_step` | number of initial steps trained with the message and adversarial losses only |
| `optimize.lambda_m_eff`, `lambda_m_final`, `lambda_m_decay_start/end` | message weight after the first step and its geometric decay (epochs) |
| `optimize.lambda_b_final`, `lambda_b_ramp_start/end` | geometric ramp of the loudness weight (epochs) |
| `optimize.msg_branch_weights`, `msg_branch_weights_from_epoch` | (telephony, clean) weights of the message loss and the epoch they start |
| `adv` | enable the discriminator |
| `iter.data_divider` | train on `1/N` of the data |

Keys that are absent take the defaults of the legacy model, so
`config/train_legacy_complex.yaml` needs none of the newer keys.

### wandb

With `wandb.enabled: true` in the train config, run `wandb login` once before
training. Credentials are never read from the config files; do not store them
there. The login is checked before the dataset scan. To train without
logging, set `wandb.enabled: false`.

## Evaluation

```bash
bash ../scripts/run_evaluation.sh             # all suites, tables in results/evals/
python benchmark_latency.py --devices cuda cpu --wav /path/to/clip_16k.wav
./shs/train_ablation.sh no_telephony
```

The causal suite needs `RTSW_RIR_ROOT` (unpacked SLR28 archive) and
`RTSW_TEST_RIR_LIST` (default `config/rirs/test_real.txt`);
`scripts/run_evaluation.sh` sets both from `DATA_ROOT`.

Distortion names: `gaussian_noise_20` is white Gaussian noise at 10 dB SNR
(`ratio` 20, SNR = `ratio / 2` dB); `pink_noise` is pink noise at 20 dB SNR.
