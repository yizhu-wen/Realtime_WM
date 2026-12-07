import os

import torch
import torch.nn as nn
from torch.nn import LeakyReLU
from .blocks import (
    FCBlock,
    Conv2Encoder,
    WatermarkEmbedder,
    WatermarkExtracter,
    ReluBlock,
)
from distortions.frequency import TacotronSTFT, fixed_STFT
import julius
import torch.nn.functional as F
from silero_vad import load_silero_vad
from torchaudio.functional import resample as tf_resample
from torchaudio.functional import (
    fftconvolve,
    add_noise,
)

import torchaudio
from typing import Dict
import math
import numpy as np


def causal_rms_gate(x, alpha, thr_lo, thr_hi):
    """Zero-lookahead energy gate. x [B, T] -> g [B, T] in [0, 1].

        E[n]   = (1 - alpha) * E[n-1] + alpha * x[n]^2,   E[-1] = 0
        rms[n] = sqrt(E[n] + 1e-12)
        g[n]   = clamp((rms[n] - thr_lo) / (thr_hi - thr_lo), 0, 1)

    g[n] depends on x[0..n] only, so it can be applied sample by sample with no
    buffering. The recursion is evaluated exactly (float64 lfilter), so this
    batch version and a per-sample loop agree to machine precision. The gate
    carries no gradient; it is a function of the host signal only.
    """
    from scipy.signal import lfilter

    x2 = x.detach().to(torch.float64).cpu().numpy() ** 2
    e = lfilter([alpha], [1.0, -(1.0 - alpha)], x2, axis=-1)
    g = np.clip((np.sqrt(e + 1e-12) - thr_lo) / (thr_hi - thr_lo), 0.0, 1.0)
    return torch.from_numpy(g).to(device=x.device, dtype=x.dtype)

# Optional: set up a small constant
EPS = 1e-9

_RIR_CACHE: Dict[int, torch.Tensor] = {}  # sr -> rir


def _get_rir(target_sr: int) -> torch.Tensor:
    """Download/load the demo room impulse response, resampled to target_sr. Returns [1, T]."""
    if target_sr in _RIR_CACHE:
        return _RIR_CACHE[target_sr]

    try:
        from torchaudio.utils import download_asset

        SAMPLE_RIR = download_asset(
            "tutorial-assets/Lab41-SRI-VOiCES-rm1-impulse-mc01-stu-clo-8000hz.wav"
        )
        rir_raw, rir_sr = torchaudio.load(SAMPLE_RIR)
    except Exception as e:
        raise RuntimeError(f"failed to load RIR asset: {e}")

    if rir_sr != target_sr:
        rir_raw = tf_resample(rir_raw, rir_sr, target_sr)

    rir = rir_raw[:, int(target_sr * 1.01) : int(target_sr * 1.3)]
    rir = rir / torch.linalg.vector_norm(rir, ord=2)

    _RIR_CACHE[target_sr] = rir
    return rir




class Encoder(nn.Module):
    def __init__(self, process_config, model_config, train_config, msg_length):
        super(Encoder, self).__init__()
        self.name = "conv2"
        self.win_dim = int((process_config["mel"]["n_fft"] / 2) + 1)
        self.add_carrier_noise = False
        self.block = model_config["conv2"]["block"]
        self.layers_CE = model_config["conv2"]["layers_CE"]
        self.EM_input_dim = model_config["conv2"]["hidden_dim"] + 3
        self.layers_EM = model_config["conv2"]["layers_EM"]
        self.n_fft = process_config["mel"]["n_fft"]
        self.hop_length = process_config["mel"]["hop_length"]
        self.win_length = process_config["mel"]["win_length"]
        self.sampling_rate = process_config["audio"]["or_sample_rate"]
        self.vad = load_silero_vad()
        self.vad_threshold = 0.50
        # watermark.gate_mode selects how the predicted watermark is gated:
        #   "silero_vad"  Silero VAD on 512-sample (32 ms) packets (default)
        #   "causal_rms"  sample-by-sample energy gate, see causal_rms_gate
        #   "none"        no gate
        # watermark.use_vad: false is an alias for gate_mode: "none". The VAD
        # module is always constructed so that checkpoints load in every mode.
        _wm = train_config.get("watermark", {})
        self.use_vad = bool(_wm.get("use_vad", True))
        self.gate_mode = str(
            _wm.get("gate_mode", "silero_vad" if self.use_vad else "none")
        ).lower()
        assert self.gate_mode in ("silero_vad", "causal_rms", "none"), self.gate_mode
        self.use_vad = self.gate_mode == "silero_vad"
        self.gate_tau_ms = float(_wm.get("gate_tau_ms", 8.0))
        self.gate_thr_lo = float(_wm.get("gate_thr_lo", 0.005))
        self.gate_thr_hi = float(_wm.get("gate_thr_hi", 0.02))
        self.gate_alpha = 1.0 - math.exp(
            -1.0 / (self.gate_tau_ms * 1e-3 * self.sampling_rate)
        )
        self.voice_prefilling = (
            int(
                (
                    (process_config["audio"]["audio_prefilling"] + 0.05)
                    * self.sampling_rate
                )
                // self.hop_length
            )
            - 1
        )  # 204
        self.delay_amt = int(
            (train_config["watermark"]["delay_amt_second"] * self.sampling_rate)
            // self.hop_length
            + 1
        )  # 51
        self.future_amt = (
            int(
                (train_config["watermark"]["future_amt_second"] * self.sampling_rate)
                // self.hop_length
                + 1
            )
            - 1
        )  # 50
        self.power = 1.0
        # First sample that can carry a watermark: the prefill plus the
        # look-ahead gap. Derived from the same config the chunk loop uses so
        # it tracks changes to audio_prefilling / delay / future amounts.
        self.offset_samples = (
            self.voice_prefilling + self.future_amt - 1
        ) * self.hop_length


        # Message projection. watermark.freq_repeat (default true): the message
        # is projected to win_dim / 2 values and tiled over both halves of the
        # frequency axis; the decoder averages the two halves. false: the
        # message is projected to all win_dim bins, without tiling.
        self.freq_repeat = bool(train_config["watermark"].get("freq_repeat", True))
        self.msg_linear_in = FCBlock(
            msg_length,
            self.win_dim // 2 if self.freq_repeat else self.win_dim,
            activation=LeakyReLU(inplace=True),
        )

        # stft transform
        self.stft = fixed_STFT(
            process_config["mel"]["n_fft"],
            process_config["mel"]["hop_length"],
            process_config["mel"]["win_length"],
        )

        self.ENc = Conv2Encoder(
            input_channel=2,
            hidden_dim=model_config["conv2"]["hidden_dim"],
            block=self.block,
            n_layers=self.layers_CE,
        )

        self.EM = WatermarkEmbedder(
            input_channel=self.EM_input_dim,
            hidden_dim=model_config["conv2"]["hidden_dim"],
            block=self.block,
            n_layers=self.layers_EM,
        )

    def pad_w_zero_stft(self, input_stft, watermark_stft, voice_prefilling):
        """
        Pad the watermarked stft output with zeros on the left + right,
        respecting future_amt and chunk-based offsets.
        """

        zeros_right_len = (
            input_stft.shape[3]
            - watermark_stft.shape[3]
            - (voice_prefilling + self.future_amt)
        )
        if zeros_right_len < 0:
            # guard against a negative length
            zeros_right_len = 0

        zeros_left = torch.zeros_like(
            input_stft[:, :, :, : voice_prefilling + self.future_amt]
        )
        zeros_right = torch.zeros_like(input_stft[:, :, :, :zeros_right_len])

        actual_watermark = (
            torch.cat([zeros_left, watermark_stft, zeros_right], dim=3) + EPS
        )
        return actual_watermark, zeros_right

    def forward(self, x, msg, global_step):
        self.stft.num_samples = x.shape[-1]
        _, _, stft_result = self.stft.transform(x)
        # Evaluate how many chunks we can process
        # 2s input + 0.5s calculation delay
        # 2.00*16000 = 32000
        # 32800 // hop_length + 1 = 201 center=True
        # 0.5s*16000 = 8000
        # 8000 // hop_length + 1 = 51 center=True
        # Predict future 0.5s watermark
        # 0.5*16000 = 8000
        # 8000 // hop_length + 1 =51
        if (
            int(
                (stft_result.shape[-1] - (self.voice_prefilling + self.future_amt))
                / self.delay_amt
            )
            <= 0
        ):
            return None  # Not enough frames for a chunk

        list_of_watermarks = []
        for i in range(
            int(
                (stft_result.shape[-1] - (self.voice_prefilling + self.future_amt))
                / self.delay_amt
            )
        ):
            carrier_encoded = self.ENc(
                stft_result[
                    :,
                    :,
                    :,
                    i * self.delay_amt : self.voice_prefilling + i * self.delay_amt,
                ]
            )
            # torch.Size([B, 1, 81])
            # torch.Size([B, 81, 1])
            # torch.Size([B, 1, 81, 1])
            # torch.Size([B, 1, 162, 201])
            watermark_encoded = (
                self.msg_linear_in(msg)
                .transpose(1, 2)
                .unsqueeze(1)
                .repeat(1, 1, 2 if self.freq_repeat else 1, carrier_encoded.shape[3])
            )

            concatenated_feature = torch.cat(
                (
                    carrier_encoded,
                    stft_result[
                        :,
                        :,
                        :,
                        i * self.delay_amt : self.voice_prefilling + i * self.delay_amt,
                    ],
                    watermark_encoded,
                ),
                dim=1,
            )
            # [B, 2, bins, length]
            # Embed the watermark
            carrier_watermarked = self.EM(concatenated_feature)
            # collect the predicted watermark chunk
            list_of_watermarks.append(carrier_watermarked)

        if len(list_of_watermarks) > 0:
            watermark = torch.cat(list_of_watermarks, dim=-1)
            all_watermark_stft, zeros_right = self.pad_w_zero_stft(
                stft_result, watermark, self.voice_prefilling
            )
            del list_of_watermarks
            all_watermark_stft = all_watermark_stft + 0.0000001

            # Recompute magnitude & phase
            real_part = all_watermark_stft[:, 0, :, :]
            imag_part = all_watermark_stft[:, 1, :, :]
            spect = torch.sqrt(real_part**2 + imag_part**2)
            phase = torch.atan2(imag_part, real_part)

            y = self.stft.inverse(spect, phase).squeeze(1)
            del spect, phase, real_part, imag_part, all_watermark_stft

            if self.gate_mode == "none":
                return y, zeros_right.shape[-1]
            if self.gate_mode == "causal_rms":
                g = causal_rms_gate(
                    x, self.gate_alpha, self.gate_thr_lo, self.gate_thr_hi
                )
                n = min(g.shape[-1], y.shape[-1])
                y = y.clone()
                y[..., :n] = y[..., :n] * g[..., :n]
                y[..., n:] = 0
                return y, zeros_right.shape[-1]

            with torch.no_grad():
                # Chunk-level speech probabilities, [B, C]
                batch_chunk_probs = self.vad.audio_forward(x, sr=self.sampling_rate)
            p = batch_chunk_probs.to(device=y.device, dtype=y.dtype)

            # Silero VAD with a hard threshold. Silero emits one probability
            # per 512-sample chunk, so the mask is expanded by 512.
            chunk_mask = (p > self.vad_threshold).to(y.dtype)  # [B, C]
            sample_masks = torch.repeat_interleave(chunk_mask, 512, dim=1)
            # the last chunk is zero-padded by silero, so trim to the audio
            if sample_masks.shape[-1] < self.stft.num_samples:
                sample_masks = F.pad(
                    sample_masks,
                    (0, self.stft.num_samples - sample_masks.shape[-1]),
                )
            sample_masks = sample_masks[:, : self.stft.num_samples]

            masked_y = y * sample_masks

            return masked_y, zeros_right.shape[-1]
        else:
            print("input too short for one watermark chunk")
            return None


class Decoder(nn.Module):
    def __init__(self, process_config, model_config, train_config, msg_length):
        super(Decoder, self).__init__()
        self.original_sample_rate = process_config["audio"]["or_sample_rate"]
        self.mel_transform = TacotronSTFT(
            filter_length=process_config["mel"]["n_fft"],
            hop_length=process_config["mel"]["hop_length"],
            win_length=process_config["mel"]["win_length"],
        )
        self.win_dim = int((process_config["mel"]["n_fft"] / 2) + 1)
        self.hop_length = process_config["mel"]["hop_length"]
        self.distortion = train_config["optimize"]["distortion"]
        self.cutoff_freq_low = 300
        self.cutoff_freq_high = 3400
        # Telephony-channel options. The defaults give the legacy channel
        # (single VOiCES RIR, centred convolution, no time shift), so configs
        # without these keys behave as before.
        opt = train_config["optimize"]
        self.rir_mode = opt.get("rir_mode", "same")  # "same" | "causal"
        assert self.rir_mode in ("same", "causal"), self.rir_mode
        self.rir_train_list = opt.get("rir_train_list")  # dir or manifest
        # root of the manifest paths; RTSW_RIR_ROOT overrides the config value
        self.rir_root = os.environ.get("RTSW_RIR_ROOT") or opt.get("rir_root")
        # Random delay in [0, random_shift_max) samples after the RIR. The
        # decoder mean-pools over frames and is therefore invariant to
        # whole-hop delays; a range of one hop covers the remaining alignments.
        self.random_shift_max = int(opt.get("random_shift_max", 0))
        # Apply the random delay to the clean (identity) branch as well.
        self.shift_clean = bool(opt.get("shift_clean", False))
        # Random polarity inversion per item. true / "all": applied before
        # both branches. "channel": applied to the telephony branch only.
        rp = opt.get("random_polarity", False)
        self.random_polarity = (
            "all" if rp is True else (str(rp).lower() if rp else "")
        )
        assert self.random_polarity in ("", "all", "channel"), rp
        self.phone_snr_min = int(opt.get("phone_snr_min", 20))
        self.phone_snr_max = int(opt.get("phone_snr_max", 26))  # exclusive
        self._rir_bank = None  # [K, L], loaded on first use
        self.block = model_config["conv2"]["block"]
        # Extractor input representation.
        #   "complex"            (Re, Im) of the STFT, 2 channels (legacy model)
        #   "linear_mag"/"mag"   sqrt(Re^2 + Im^2 + eps^2), 1 channel
        #   "logmag"             log of the above, 1 channel
        # The magnitude inputs are invariant to polarity.
        self.decoder_input = str(opt.get("decoder_input", "complex")).lower()
        if self.decoder_input == "linear_mag":
            self.decoder_input = "mag"
        assert self.decoder_input in ("complex", "mag", "logmag"), self.decoder_input
        self.decoder_log_eps = float(opt.get("decoder_log_eps", 1e-6))
        self.EX = WatermarkExtracter(
            input_channel=2 if self.decoder_input == "complex" else 1,
            hidden_dim=model_config["conv2"]["hidden_dim"],
            block=self.block,
        )
        self.stft = fixed_STFT(
            process_config["mel"]["n_fft"],
            process_config["mel"]["hop_length"],
            process_config["mel"]["win_length"],
        )

        # See Encoder: with freq_repeat false all win_dim bins are read
        # instead of the average of the two frequency halves.
        self.freq_repeat = bool(train_config["watermark"].get("freq_repeat", True))
        self.msg_linear_out = FCBlock(
            self.win_dim // 2 if self.freq_repeat else self.win_dim,
            msg_length,
            activation=LeakyReLU(inplace=True),
        )

    def _pool(self, extracted_wm):
        """[B, win_dim, T] -> [B, 1, win_dim/2] (or [B, 1, win_dim])."""
        if not self.freq_repeat:
            return torch.mean(extracted_wm, dim=2, keepdim=True).transpose(1, 2)
        low, high = extracted_wm.chunk(2, dim=1)  # each [B, win_dim / 2, T]
        low_msg = torch.mean(low, dim=2, keepdim=True).transpose(1, 2)
        high_msg = torch.mean(high, dim=2, keepdim=True).transpose(1, 2)
        return (low_msg + high_msg) / 2

    def _train_rirs(self, device):
        """The training RIR bank as one [K, L] tensor on `device`."""
        if self._rir_bank is None:
            if self.rir_train_list:
                from distortions.rir_bank import load_rir_bank, stack_bank

                self._rir_bank = stack_bank(
                    load_rir_bank(
                        self.rir_train_list, self.original_sample_rate,
                        root=self.rir_root,
                    )
                )
            else:
                self._rir_bank = _get_rir(self.original_sample_rate)
        if self._rir_bank.device != device:
            self._rir_bank = self._rir_bank.to(device)
        return self._rir_bank

    def _random_delay(self, y):
        """Delay each item of [B, T] by its own draw from [0, random_shift_max),
        zero-filling the start and keeping the length."""
        S = self.random_shift_max
        if S <= 0:
            return y
        T = y.shape[-1]
        shifts = torch.randint(0, S, (y.shape[0],), device=y.device)
        padded = F.pad(y, (S, 0))
        idx = (S - shifts).unsqueeze(1) + torch.arange(T, device=y.device).unsqueeze(0)
        return padded.gather(1, idx)

    def _telephony_causal(self, y):
        """Causal room response -> sub-hop delay -> noise -> 300-3400 Hz."""
        bank = self._train_rirs(y.device)
        B, T = y.shape
        rir = bank[torch.randint(0, bank.shape[0], (B,), device=y.device)]
        # mode="full" truncated to the input length: output sample n depends
        # only on input samples <= n.
        rir_applied = fftconvolve(y, rir, mode="full")[..., :T]
        rir_applied = self._random_delay(rir_applied)
        snr_db = torch.randint(
            self.phone_snr_min, self.phone_snr_max, (B,), device=y.device
        )
        bg_added = add_noise(rir_applied, torch.randn_like(y), snr_db)
        return julius.bandpass_filter(
            bg_added,
            cutoff_low=self.cutoff_freq_low / self.original_sample_rate,
            cutoff_high=self.cutoff_freq_high / self.original_sample_rate,
        )

    def _extractor_input(self, spect, stft_result):
        if self.decoder_input == "complex":
            return stft_result
        # The floor is applied inside the square root: the gradient of the
        # unfloored magnitude is undefined where the input is exactly zero,
        # which occurs in zero-padded batch items.
        re, im = stft_result[:, 0], stft_result[:, 1]
        mag = torch.sqrt(re * re + im * im + self.decoder_log_eps ** 2)
        if self.decoder_input == "mag":
            return mag.unsqueeze(1)
        return torch.log(mag).unsqueeze(1)

    def forward(self, y, global_step=1):
        sign = None
        if self.distortion and self.random_polarity:
            sign = (
                torch.randint(0, 2, (y.shape[0], 1), device=y.device) * 2 - 1
            ).to(y.dtype)
        if sign is not None and self.random_polarity == "all":
            y = y * sign
        y_identity = y
        if self.distortion and self.shift_clean:
            y_identity = self._random_delay(y)
        if self.distortion and self.rir_mode == "causal":
            y_d = self._telephony_causal(
                y * sign if self.random_polarity == "channel" else y
            )
        elif self.distortion:
            # Legacy telephony channel: room response, background noise,
            # band-limiting. mode="same" is a centred (non-causal) convolution;
            # rir_mode: "causal" uses mode="full" truncated to the input length.
            rir = _get_rir(self.original_sample_rate).to(y.device)
            rir_applied = fftconvolve(y, rir, mode="same")
            snr_db = torch.randint(20, 26, (1,), device=y.device)
            bg_added = add_noise(rir_applied, torch.randn_like(y), snr_db)

            y_d = julius.bandpass_filter(
                bg_added,
                cutoff_low=self.cutoff_freq_low / self.original_sample_rate,
                cutoff_high=self.cutoff_freq_high / self.original_sample_rate,
            )

        else:
            y_d = y

        spect, phase, stft_result = self.stft.transform(y_d.squeeze(1))
        stft_result = self._extractor_input(spect, stft_result)
        extracted_wm = self.EX(stft_result).squeeze(1)  # (B, win_dim, length)
        # time-average, and average the two frequency halves when freq_repeat
        msg_avg = self._pool(extracted_wm)
        msg = self.msg_linear_out(msg_avg)

        spect_identity, _, stft_result_identity = self.stft.transform(y_identity)
        stft_result_identity = self._extractor_input(
            spect_identity, stft_result_identity
        )
        extracted_wm_identity = self.EX(stft_result_identity).squeeze(1)
        msg_avg_identity = self._pool(extracted_wm_identity)
        msg_identity = self.msg_linear_out(msg_avg_identity)
        del stft_result, stft_result_identity, extracted_wm, extracted_wm_identity
        return msg, msg_identity


class Discriminator(nn.Module):
    def __init__(self, process_config):
        super(Discriminator, self).__init__()
        self.conv = nn.Sequential(
            ReluBlock(2, 16, 3, 1, 1),
            ReluBlock(16, 32, 3, 1, 1),
            ReluBlock(32, 64, 3, 1, 1),
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
        )
        self.linear = nn.Linear(64, 1)
        self.stft = fixed_STFT(
            process_config["mel"]["n_fft"],
            process_config["mel"]["hop_length"],
            process_config["mel"]["win_length"],
        )

    def forward(self, x):
        _, _, stft_result = self.stft.transform(x)
        x = self.conv(stft_result)
        x = x.squeeze(2).squeeze(2)
        x = self.linear(x)
        return x
