"""Streaming latency of RT-SW, measured on a chunk-by-chunk implementation.

`Encoder.forward` processes a whole utterance at once. This script runs the
same weights as a stream, packet by packet, and reports three things:

  1. Equivalence. The streamed watermark is compared sample by sample with the
     offline `Encoder.forward` output on an utterance, to verify that the
     offline evaluation matches what a streaming sender emits.
  2. Test A, the background path: predicting one 0.51 s watermark chunk from
     2.05 s of past speech (STFT -> ENc -> message repeat -> EM -> ISTFT).
     Fired once per 0.51 s; has to finish inside the look-ahead gap.
  3. Test B, the live path, which depends on watermark.gate_mode.
     causal_rms (config/train.yaml): one first-order recursion on x[n]^2 plus
     a multiply-add per sample; nothing is buffered, and the per-sample loop
     here is checked against the batch gate in Encoder.forward.
     silero_vad (legacy config): one Silero VAD step per 32 ms packet plus the
     gated addition of the already-predicted watermark, so the sender buffers
     one 32 ms packet.
     none: addition of a watermark sample computed earlier; nothing is
     buffered, and the stream is simulated sample by sample
     (--packet_samples 1).

    python benchmark_latency.py --devices cuda cpu

Timing is causal by construction: the stream simulator asserts that every
chunk only reads samples that arrived before the first sample it writes.
"""

import argparse
import glob
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
import yaml

warnings.filterwarnings("ignore")

from librosa.util import tiny  # noqa: E402
from distortions.frequency import window_sumsquare  # noqa: E402
from model.conv2_mel_modules import Encoder  # noqa: E402

VAD_PACKET = 512  # Silero's fixed step at 16 kHz: 32 ms


class StreamingEmbedder:
    """Chunk-by-chunk RT-SW sender built on a trained `Encoder`'s weights.

    Sample bookkeeping (hop H=160, n_fft N=322, half=N//2=161): STFT frame f is
    centred on sample f*H and spans [f*H-half, f*H+half). Chunk i reads frames
    [D*i, D*i+P) and writes frames [P+Fu+D*i, P+Fu+D*(i+1)), with P=204 prefill
    frames, D=51 frames per chunk, Fu=50 look-ahead frames.
    """

    def __init__(self, enc, msg, packet=None):
        self.enc = enc
        self.msg = msg
        self.use_vad = bool(getattr(enc, "use_vad", True))
        self.gate_mode = getattr(enc, "gate_mode", "silero_vad" if self.use_vad else "none")
        # Samples the live path holds before it can emit them. Silero needs
        # whole 512-sample packets; with no gate any packet size works, down
        # to a single sample.
        self.packet = VAD_PACKET if self.use_vad else int(packet or 1)
        self.H = enc.hop_length
        self.N = enc.n_fft
        self.half = self.N // 2
        self.P = enc.voice_prefilling
        self.D = enc.delay_amt
        self.Fu = enc.future_amt
        self.ctx_len = (self.P - 1) * self.H + self.N  # samples one chunk reads
        self.piece_len = (self.D - 1) * self.H + self.N  # samples one chunk writes
        # First sample chunk i writes, minus one past the last sample it reads.
        # This is the real compute deadline for the background path.
        self.deadline_samples = (
            (self.P + self.Fu) * self.H - self.half
        ) - ((self.P - 1) * self.H + self.half)
        # Overlap-add normaliser. The offline inverse divides by the squared
        # window sum over all frames; away from the utterance edges that is
        # periodic in the hop, so one period is all a stream needs.
        ws = window_sumsquare(
            enc.stft.window, 64, hop_length=self.H, win_length=enc.win_length,
            n_fft=self.N, dtype=np.float32,
        )
        mid = 32 * self.H
        self.ws_period = torch.from_numpy(ws[mid : mid + self.H].copy())
        assert float(self.ws_period.min()) > tiny(ws)
        self.scale = float(self.N) / self.H

    def ctx_start(self, i):
        """First sample (may be negative for i=0: reflect padding) chunk i reads."""
        return self.D * i * self.H - self.half

    def out_start(self, i):
        """First sample chunk i writes."""
        return (self.P + self.Fu + self.D * i) * self.H - self.half

    @torch.no_grad()
    def predict(self, ctx):
        """ctx: [1, ctx_len] past speech -> [piece_len] un-normalised OLA piece."""
        enc = self.enc
        ft = F.conv1d(ctx.unsqueeze(1), enc.stft.forward_basis, stride=self.H)
        cut = self.half + 1
        stft = torch.stack([ft[:, :cut, :], ft[:, cut:, :]], dim=1)  # [1,2,F,P]
        carrier = enc.ENc(stft)
        wm_feat = (
            enc.msg_linear_in(self.msg).transpose(1, 2).unsqueeze(1)
            .repeat(1, 1, 2 if enc.freq_repeat else 1, carrier.shape[3])
        )
        out = enc.EM(torch.cat((carrier, stft, wm_feat), dim=1))  # [1,2,F,D]
        rec = torch.cat([out[:, 0], out[:, 1]], dim=1)
        piece = F.conv_transpose1d(rec, enc.stft.inverse_basis, stride=self.H)
        return piece[0, 0]

    @torch.no_grad()
    def run(self, x):
        """Stream utterance x [T] packet by packet. Returns the gated watermark
        [T] and the number of chunks predicted."""
        enc, dev = self.enc, x.device
        T = x.shape[-1]
        ola = torch.zeros(T + self.piece_len + self.N, device=dev)
        out = torch.zeros(T, device=dev)
        # The offline STFT reflect-pads the utterance start; a stream can build
        # the same 161 samples once it has heard the first 162.
        head = None
        n_frames_total = T // self.H + 1
        n_chunks_total = max(0, int((n_frames_total - (self.P + self.Fu)) / self.D))
        next_chunk = 0
        PK = self.packet
        if self.use_vad:
            enc.vad.reset_states()
        wsp = self.ws_period.to(dev)
        if not self.use_vad:
            # the normaliser depends on the sample index only
            norm = self.scale / wsp[(torch.arange(T, device=dev) + self.half) % self.H]
        rms_gate = self.gate_mode == "causal_rms"
        if rms_gate:
            xs = x.detach().double().cpu().numpy()  # read below one sample at a time
            a_, lo_, hi_ = enc.gate_alpha, enc.gate_thr_lo, enc.gate_thr_hi
            E = 0.0  # the gate's entire state
        for c in range((T + PK - 1) // PK):
            lo, hi = c * PK, min((c + 1) * PK, T)
            received = hi  # samples [0, hi) have arrived
            if head is None and received > self.half:
                head = x[1 : self.half + 1].flip(0)
            # Background path: fire every chunk whose context is complete.
            while next_chunk < n_chunks_total:
                s = self.ctx_start(next_chunk)
                e = s + self.ctx_len
                if e > received:
                    break
                if s < 0:
                    ctx = torch.cat([head, x[:e]])
                else:
                    ctx = x[s:e]
                o = self.out_start(next_chunk)
                # causality: nothing it writes precedes what it has read
                assert o - e == self.deadline_samples and o >= received - PK
                ola[o : o + self.piece_len] += self.predict(ctx[None])
                next_chunk += 1
            if rms_gate:
                # Live path, energy gate: sample n needs x[n] and E[n-1] only.
                g = []
                for n in range(lo, hi):
                    v = float(xs[n])
                    E = (1.0 - a_) * E + a_ * v * v
                    g.append(min(max(((E + 1e-12) ** 0.5 - lo_) / (hi_ - lo_), 0.0), 1.0))
                out[lo:hi] = ola[lo:hi] * norm[lo:hi] * torch.tensor(g, device=dev, dtype=out.dtype)
                continue
            if not self.use_vad:
                # Live path, no gate: emit the watermark predicted earlier.
                # Nothing here reads x[lo:hi], so no input sample is held back.
                out[lo:hi] = ola[lo:hi] * norm[lo:hi]
                continue
            # Live path: VAD on this packet, then gated addition.
            pkt = x[lo:hi]
            if pkt.shape[0] < VAD_PACKET:
                pkt = F.pad(pkt, (0, VAD_PACKET - pkt.shape[0]))
            p = enc.vad(pkt[None], enc.sampling_rate)
            gate = (p.reshape(-1)[0] > enc.vad_threshold).to(x.dtype)
            idx = torch.arange(lo, hi, device=dev)
            wm = ola[lo:hi] / wsp[(idx + self.half) % self.H] * self.scale
            out[lo:hi] = wm * gate
        return out, next_chunk


def stats(ms):
    a = np.asarray(ms)
    return {
        "mean_ms": float(a.mean()), "std_ms": float(a.std(ddof=1)),
        "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)), "max_ms": float(a.max()),
    }


def timeit(fn, warmup, iters, sync):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        out.append((time.perf_counter() - t0) * 1e3)
    return stats(out)


def build(args, dev):
    pc = yaml.safe_load(open(args.process_config))
    mc = yaml.safe_load(open(args.model_config))
    tc = yaml.safe_load(open(args.train_config))
    n = tc["watermark"]["length"]
    enc = Encoder(pc, mc, tc, n).to(dev).eval()
    ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
    enc.load_state_dict(ck["encoder"])
    return enc, n, tc


def pick_wav(args, tc):
    if args.wav:
        return args.wav
    files = sorted(glob.glob(os.path.join(tc["path"]["raw_path"], "val", "*.wav")))
    import soundfile as sf

    for f in files:  # first clip of at least 8 s
        if sf.info(f).frames >= 8 * 16000:
            return f
    raise SystemExit("no --wav given and no >=8 s clip under raw_path/val")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/rtsw_linmag_0msgate_hold7_ep13.pth.tar")
    ap.add_argument("-p", "--process_config", default="./config/process.yaml")
    ap.add_argument("-m", "--model_config", default="./config/model.yaml")
    ap.add_argument("-t", "--train_config", default="./config/train.yaml")
    ap.add_argument("--devices", nargs="+", default=["cuda", "cpu"])
    ap.add_argument("--wav", default="", help="utterance for the equivalence check")
    ap.add_argument("--cpu_threads", nargs="+", type=int, default=[1, 4],
                    help="intra-op thread counts to time on CPU")
    ap.add_argument("--packet_samples", type=int, default=1,
                    help="live-path packet for a model without the VAD gate "
                         "(with the gate it is fixed at 512)")
    ap.add_argument("--out", default="results/latency/latency.json")
    args = ap.parse_args()

    import soundfile as sf

    cpu_model = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    report = {"ckpt": args.ckpt, "torch": torch.__version__, "cpu": cpu_model,
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
              "runs": {}}
    default_threads = torch.get_num_threads()

    for name in args.devices:
        if name == "cuda" and not torch.cuda.is_available():
            print("cuda requested but unavailable, skipping")
            continue
        dev = torch.device("cuda:0" if name == "cuda" else "cpu")
        enc, n_bits, tc = build(args, dev)
        torch.manual_seed(0)
        msg = (torch.randint(0, 2, (1, 1, n_bits), device=dev).float() * 2) - 1
        se = StreamingEmbedder(enc, msg, args.packet_samples)

        if "model" not in report:
            learned = sum(
                p.numel() for k, p in enc.named_parameters() if not k.startswith("vad.")
            )
            vad_p = sum(p.numel() for k, p in enc.named_parameters() if k.startswith("vad."))
            report["model"] = {
                "encoder_learned_params": learned, "silero_vad_params": vad_p,
                "context_s": se.ctx_len / 16000, "chunk_s": se.D * se.H / 16000,
                "lookahead_frames": se.Fu,
                "vad_gate": se.use_vad,
                "gate_mode": se.gate_mode,
                "live_path_buffer_samples": se.packet if se.use_vad else 0,
                "live_path_buffer_ms": se.packet / 16.0 if se.use_vad else 0.0,
                "stream_packet_samples": se.packet,
                "deadline_ms": se.deadline_samples / 16.0,
                "first_watermarked_sample_s": se.out_start(0) / 16000,
            }
            m = report["model"]
            print(f"encoder learned params: {learned:,} (+ Silero VAD {vad_p:,}, frozen"
                  f"{'' if se.use_vad else ', NOT USED: use_vad is false'})")
            _live = {"silero_vad": "VAD gate, buffers one 32 ms packet",
                     "causal_rms": "causal RMS energy gate, buffers 0 samples (0.00 ms)",
                     "none": "no gate, buffers 0 samples (0.00 ms)"}[se.gate_mode]
            print(f"live path: {_live}; "
                  f"stream simulated in packets of {se.packet} sample(s)")
            print(f"context {m['context_s']:.3f} s -> chunk {m['chunk_s']:.3f} s, "
                  f"compute deadline {m['deadline_ms']:.1f} ms, "
                  f"cold start {m['first_watermarked_sample_s']:.2f} s")

        # ---- 1. streamed output == offline Encoder.forward
        wav = pick_wav(args, tc)
        a, sr = sf.read(wav, dtype="float32")
        assert sr == 16000, sr
        x = torch.from_numpy(a if a.ndim == 1 else a[:, 0]).to(dev)
        with torch.no_grad():
            ref = enc(x[None], msg, 1)[0][0]
            got, n_chunks = se.run(x)
        err = (got - ref).abs().max().item()
        rel_db = 10 * torch.log10(((got - ref) ** 2).mean() / (ref**2).mean() + 1e-30).item()
        eq = {"wav_s": x.shape[-1] / 16000, "chunks": n_chunks,
              "max_abs_err": err, "wm_peak": ref.abs().max().item(),
              "err_rel_db": rel_db}
        print(f"\n[{name}] streaming vs offline on {x.shape[-1]/16000:.1f} s clip, "
              f"{n_chunks} chunks: max|diff| {err:.2e} (watermark peak "
              f"{eq['wm_peak']:.2e}), error {rel_db:.1f} dB below the watermark")

        ctx = torch.randn(1, se.ctx_len, device=dev) * 0.05
        pkt = torch.randn(1, VAD_PACKET, device=dev) * 0.05
        wm_pkt = torch.randn(1, VAD_PACKET, device=dev) * 1e-3
        sync = torch.cuda.synchronize if name == "cuda" else (lambda: None)

        def step_a():
            se.predict(ctx)

        one, wm_one = pkt[:, :1].clone(), wm_pkt[:, :1].clone()

        def step_b():
            with torch.no_grad():
                if se.use_vad:
                    p = enc.vad(pkt, 16000)
                    _ = pkt + wm_pkt * (p > enc.vad_threshold).to(pkt.dtype)
                elif se.gate_mode != "causal_rms":
                    _ = one + wm_one  # the whole live path: one addition

        gate_state = [0.0]
        ga, glo, ghi = enc.gate_alpha, enc.gate_thr_lo, enc.gate_thr_hi

        def step_b_gate(v=0.05, w=1e-3):  # plain floats: one sample of the live path
            e = (1.0 - ga) * gate_state[0] + ga * v * v
            gate_state[0] = e
            return v + w * min(max(((e + 1e-12) ** 0.5 - glo) / (ghi - glo), 0.0), 1.0)

        thread_cfgs = [None] if name == "cuda" else args.cpu_threads
        for th in thread_cfgs:
            if th is not None:
                torch.set_num_threads(th)
            key = name if th is None else f"cpu_{th}thread"
            if se.use_vad:
                enc.vad.reset_states()
            a_ = timeit(step_a, 20, 200, sync)
            b_ = timeit(step_b_gate if se.gate_mode == "causal_rms" else step_b, 50, 500,
                        (lambda: None) if se.gate_mode == "causal_rms" else sync)
            a_["rtf"] = a_["mean_ms"] / (se.D * se.H / 16.0)
            a_["deadline_fraction_p99"] = a_["p99_ms"] / (se.deadline_samples / 16.0)
            b_key = {"silero_vad": "B_packet_vad_add", "causal_rms": "B_sample_gate_add",
                     "none": "B_sample_add"}[se.gate_mode]
            report["runs"][key] = {"equivalence": eq, "A_predict_chunk": a_, b_key: b_}
            print(f"[{key}] A predict 0.51 s chunk : mean {a_['mean_ms']:.2f} ms  "
                  f"std {a_['std_ms']:.2f}  p95 {a_['p95_ms']:.2f}  p99 {a_['p99_ms']:.2f}  "
                  f"RTF {a_['rtf']:.4f}  ({100*a_['deadline_fraction_p99']:.1f}% of deadline at p99)")
            b_name = {"silero_vad": "B 32 ms packet VAD+add", "none": "B one-sample addition ",
                      "causal_rms": "B one-sample gate+add "}[se.gate_mode]
            print(f"[{key}] {b_name} : mean {b_['mean_ms']:.4f} ms  "
                  f"p95 {b_['p95_ms']:.4f}  p99 {b_['p99_ms']:.4f}")
        torch.set_num_threads(default_threads)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
