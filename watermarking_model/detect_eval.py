"""Per-utterance detection scores for one watermarking method on one corpus.

Protocol, per clip and per distortion:
  positive : y = embed(x, msg);  decode(distort(y)) -> bits matching msg
  negative : no embedding;       decode(distort(x)) -> bits matching a fresh msg

The detection statistic is the **bit-match count**, which every method supports
regardless of payload size (RT-SW/Timbre 10 bits, AudioSeal/WavMark 16,
SilentCipher 40). Under H0 it is Binomial(n, 0.5), so the negatives give an
empirical null from which a threshold at a target FPR is calibrated.

Writes an .npz of raw per-utterance scores; aggregate with detect_report.py.

  python detect_eval.py --method RTSW --dataset LibriSpeech-dev --out x.npz \
      --ckpt checkpoints/rtsw_linmag_0msgate_hold7_ep13.pth.tar
"""

import argparse
import glob
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

# name -> (attack index in distortions.dl, ratio).
#   "gaussian_noise_20": white Gaussian noise with ratio 20, i.e. 10 dB SNR
#       (see distortion.white_noise: SNR = ratio / 2 dB).
#   "phone_call": centred-RIR 300-3400 Hz channel (attack 34).
DISTORTIONS = [
    ("none", 0, 0),
    ("resample_8k", 8, 0),
    ("gaussian_noise_20", 9, 20),
    ("median_filter", 13, 3),
    ("low_pass_4k", 32, 0),
    ("high_pass_500", 15, 0),
    ("reencode", 27, 0),
    ("compression", 29, 0),
    ("noise_suppression", 28, 0),
    ("phone_call", 34, 0),
]

# --suite causal: the telephony channel applied causally, with held-out RIRs,
# with a random sub-hop delay, and through telephony codecs. "phone_call" (34)
# is the non-causal channel of the dl suite, included for reference.
DISTORTIONS_CAUSAL = [
    ("none", 0, 0),
    ("gaussian_noise_20", 9, 20),
    ("phone_call", 34, 0),
    ("phone_causal_voices", 30, 0),
    ("phone_causal_unseen", 35, 0),
    ("random_delay", 36, 0),
    ("phone_causal_voices_dly", 37, 0),
    ("phone_causal_unseen_dly", 38, 0),
    ("opus_12k_nb", 39, 12),
    ("g711_mulaw", 40, 0),
]

REPO = os.path.dirname(os.path.abspath(__file__))
# Corpus roots. Override the base with DATA_ROOT, or any single corpus with
# RTSW_<NAME>, e.g. RTSW_LJSpeech=/mnt/corpora/ljspeech_16k.
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.join(REPO, "..", "data"))
DATASETS = {
    "LibriSpeech-dev": os.path.join(DATA_ROOT, "LibriSpeech_wav", "val"),
    "LJSpeech":        os.path.join(DATA_ROOT, "LJSpeech-1.1_wav"),
    "clone_xspeaker":  os.path.join(DATA_ROOT, "clone_xspeaker_wav"),
    "resynth_hifigan": os.path.join(DATA_ROOT, "resynth_hifigan_wav"),
}
DATASETS = {k: os.path.abspath(os.environ.get(f"RTSW_{k}", v))
            for k, v in DATASETS.items()}

# Wrapper exposing embed(x, rng) / decode(x, msg) for the baseline methods.
# Only needed when --method is not RTSW.
BASELINES = os.environ.get("BASELINES_DIR", os.path.join(REPO, "..", "baselines"))


# ---------------------------------------------------------------- methods


class RTSWMethod:
    """RT-SW. The train config must match the checkpoint (--train_config)."""

    name, sr, n_bits = "RT-SW", 16000, 10

    train_config = "config/train.yaml"  # set by --train_config

    def __init__(self, ckpt):
        import torch
        import yaml

        sys.path.insert(0, REPO)
        from model.conv2_mel_modules import Decoder, Encoder

        self.torch = torch
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        pc = yaml.safe_load(open(os.path.join(REPO, "config/process.yaml")))
        mc = yaml.safe_load(open(os.path.join(REPO, "config/model.yaml")))
        tc = yaml.safe_load(open(os.path.join(REPO, self.train_config)))
        n = tc["watermark"]["length"]
        self.enc = Encoder(pc, mc, tc, n).to(self.dev).eval()
        self.dec = Decoder(pc, mc, tc, n).to(self.dev).eval()
        ck = torch.load(ckpt, map_location=self.dev, weights_only=False)
        self.enc.load_state_dict(ck["encoder"])
        self.dec.load_state_dict(ck["decoder"])
        # the decoder's own training distortion must be off: the only channel
        # applied is the one under test
        self.dec.distortion = False
        assert n == self.n_bits, n

    def random_msg(self, rng):
        return rng.integers(0, 2, self.n_bits)

    def embed(self, x, rng):
        t = self.torch.from_numpy(x)[None].to(self.dev)
        msg = self.random_msg(rng)
        m = self.torch.from_numpy(msg).float().to(self.dev)[None, None] * 2 - 1
        with self.torch.no_grad():
            out = self.enc(t, m, 1)
        if out is None:
            return None, msg
        return (t + out[0])[0].cpu().numpy().astype(np.float32), msg

    def decode(self, x, msg):
        t = self.torch.from_numpy(np.ascontiguousarray(x))[None].to(self.dev)
        with self.torch.no_grad():
            d, _ = self.dec(t, 1)
        bits = (d.squeeze().cpu().numpy() >= 0).astype(int)
        return int((bits == msg).sum())


class BaselineMethod:
    """Wraps $BASELINES_DIR/methods.py, which returns bitacc."""

    def __init__(self, key):
        sys.path.insert(0, BASELINES)
        import methods

        self.key = key
        self.impl = methods.ALL[key]()
        self.name = self.impl.name
        self.sr = self.impl.sr
        self.n_bits = self.impl.n_bits

    def random_msg(self, rng):
        # SilentCipher's payload is 5 bytes that its wrapper expands to 40 bits;
        # every other method's payload is already bits.
        if self.key == "SilentCipher":
            return rng.integers(0, 256, 5)
        return rng.integers(0, 2, self.n_bits)

    def embed(self, x, rng):
        # Timbre's encoder returns [1, 1, T] where the others return [T];
        # flatten so the distortion chain always sees a bare waveform.
        y, msg = self.impl.embed(x, rng)
        return np.asarray(y, dtype=np.float32).reshape(-1), msg

    def decode(self, x, msg):
        r = self.impl.decode(x, msg)
        return int(round(r["bitacc"] * self.n_bits))


def method_sample_rate(method):
    """The method's working rate, without instantiating it (which would import
    its whole stack)."""
    if method == "RTSW":
        return RTSWMethod.sr
    sys.path.insert(0, BASELINES)
    import methods

    return methods.ALL[method].sr


# ---------------------------------------------------------------- data


def list_clips(dataset, sr, min_samples):
    # soundfile rather than torchaudio.info, which torchaudio >= 2.9 removed.
    import soundfile as sf

    root = DATASETS[dataset]
    files = sorted(glob.glob(os.path.join(root, "**", "*.wav"), recursive=True))
    if not files:
        raise SystemExit(f"no wavs under {root}")
    keep, bad = [], 0
    for f in files:
        try:
            i = sf.info(f)
        except Exception:
            bad += 1
            continue
        # length after resampling to the method's rate must clear the minimum
        if i.frames / i.samplerate * sr >= min_samples:
            keep.append(f)
    if bad:
        print(f"  warning: {bad} files unreadable", flush=True)
    if not keep:
        raise SystemExit(
            f"{root}: {len(files)} wavs but none >= {min_samples/sr:.2f}s at {sr} Hz"
        )
    return keep


def load(path, target_sr):
    import soundfile as sf
    import scipy.signal as ss

    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x[:, 0]
    if sr != target_sr:
        x = ss.resample_poly(x, target_sr, sr).astype(np.float32)
    return np.ascontiguousarray(x)


def save(out, m, dataset, names, pos, neg, used, done, scanned=0):
    """Atomic write, so a reader never sees a half-written checkpoint."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp.npz"
    np.savez(tmp, method=m.name, dataset=dataset, n_bits=m.n_bits, sr=m.sr,
             used=used, complete=bool(done), scanned=int(scanned),
             names=np.array(names),
             **{f"pos_{n}": np.array(pos[n]) for n in names},
             **{f"neg_{n}": np.array(neg[n]) for n in names})
    os.replace(tmp, out)
    if done:
        print(f"wrote {out}  ({used} clips)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["RTSW", "Timbre", "AudioSeal", "WavMark", "SilentCipher"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    ap.add_argument("--n_items", type=int, default=0, help="0 = all")
    ap.add_argument("--start", type=int, default=0,
                    help="first clip index to score (shard lower bound)")
    ap.add_argument("--stop", type=int, default=0,
                    help="one past the last clip index; 0 = to the end")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--suite", choices=["dl", "paper", "causal"], default="dl",
                    help="dl = the original distortions.dl chain; "
                         "paper = the 12 selected AudioSeal/Timbre/"
                         "SilentCipher attacks; causal = causal / held-out "
                         "RIR / arbitrary-alignment / codec telephony")
    ap.add_argument("--train_config", default="config/train.yaml",
                    help="RT-SW only: the train config the checkpoint was "
                         "built with (sets look-ahead and message length)")
    args = ap.parse_args()
    RTSWMethod.train_config = args.train_config

    import torch
    from distortions.dl import distortion
    import yaml

    # Import before the Timbre purge below: that drops `distortions` from
    # sys.modules and this repo from sys.path so Timbre loads its own package,
    # which has no paper_attacks module.
    PaperAttacks = None
    if args.suite == "paper":
        from distortions.paper_attacks import PaperAttacks

    # Bound the cuFFT plan cache. Plans are keyed by signal shape (default
    # 4096 entries) and every clip has a different length; the plans are
    # allocated outside PyTorch's allocator and are not freed by empty_cache().
    torch.backends.cuda.cufft_plan_cache.max_size = 16

    # The distortion chain must run at the method's own sample rate, or its
    # filter cutoffs and resamplers are wrong. Read the rate off the class
    # rather than an instance, so the chain can be built before the method
    # exists (see the Timbre note below).
    sr = method_sample_rate(args.method)
    pc = yaml.safe_load(open(os.path.join(REPO, "config/process.yaml")))
    pc["audio"]["or_sample_rate"] = sr
    dist = distortion(pc)
    if args.suite == "causal":
        dist._test_rirs()  # load the held-out bank now; fails early if unset

    # TimbreWatermarking ships its own `distortions` package with the same
    # module names but a different STFT interface ([B, 1, T] instead of
    # [B, T]). Build this repo's chain first, then remove the package from
    # sys.modules and this repo from sys.path before Timbre imports its own.
    if args.method == "Timbre":
        for k in [k for k in sys.modules if k == "distortions" or
                  k.startswith("distortions.")]:
            del sys.modules[k]
        sys.path[:] = [p for p in sys.path
                       if os.path.abspath(p or os.getcwd()) != REPO]

    m = RTSWMethod(args.ckpt) if args.method == "RTSW" else BaselineMethod(args.method)
    assert m.sr == sr, (m.sr, sr)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Every method is scored on the same clips. The minimum duration is
    # RT-SW's requirement (2 s of prefill plus the delay and the lookahead)
    # and is applied to all methods.
    tc = yaml.safe_load(open(os.path.join(REPO, "config/train.yaml")))
    min_s = 2 + tc["watermark"]["delay_amt_second"] + tc["watermark"]["future_amt_second"]
    min_samples = int(min_s * m.sr)
    if args.suite == "paper":
        min_samples = int(min_samples / 0.9)   # crop_end removes 10%

    clips = list_clips(args.dataset, m.sr, min_samples)
    # Shuffle before truncating: the file lists are sorted, so a prefix would
    # cover only a few speakers or sessions. The shuffle seed is fixed and
    # independent of --seed, so every method sees the clips in the same order.
    np.random.default_rng(0).shuffle(clips)
    if args.n_items:
        clips = clips[: args.n_items]
    print(f"{m.name} / {args.dataset}: {len(clips)} clips, sr {m.sr}, {m.n_bits} bits",
          flush=True)

    # Shard bounds: disjoint index ranges over the same shuffled list let
    # several processes share a corpus; detect_report.py merges the shards.
    lo = args.start
    hi = args.stop if args.stop else len(clips)
    sharded = lo != 0 or args.stop != 0
    if sharded:
        print(f"  shard: clips [{lo}, {hi})", flush=True)

    # The paper suite uses the attacks of distortions/paper_attacks.py,
    # applied on numpy at the method's own rate, instead of the dl.py chain.
    # Protocol, resume, sharding and metrics are the same for all suites.
    if args.suite == "paper":
        PAPER_12 = ["boost", "duck", "mp3_64", "mp3_128", "aac_64", "aac_128",
                    "pink_noise", "crop_end", "ogg", "time_jitter",
                    "speech_mix_-15dB", "sample_suppress"]
        pool = [load(c, m.sr) for c in clips[-20:]]
        pa = PaperAttacks(mixer_pool=pool, seed=0, sr=m.sr)
        active = [(k, None, None) for k in PAPER_12]
    elif args.suite == "causal":
        active = DISTORTIONS_CAUSAL
    else:
        active = DISTORTIONS

    names = [d[0] for d in active]
    pos = {n: [] for n in names}
    neg = {n: [] for n in names}
    rng = np.random.default_rng(args.seed)
    used = 0
    start = 0

    # Resume an interrupted run. The clip order is deterministic (shuffled with
    # a fixed seed), so the first `scanned` entries are the ones already
    # attempted, and the message draws are replayed to keep the RNG aligned.
    if os.path.exists(args.out):
        try:
            prev = np.load(args.out, allow_pickle=True)
            have = "scanned" in prev.files
            if not bool(prev["complete"]) and have and int(prev["scanned"]) > 0:
                start = int(prev["scanned"])
                used = int(prev["used"])
                for nm in names:
                    pos[nm] = list(prev[f"pos_{nm}"])
                    neg[nm] = list(prev[f"neg_{nm}"])
                for _ in range(used):        # replay: one msg + one null per kept clip
                    m.random_msg(rng)
                    m.random_msg(rng)
                print(f"  resuming at clip {start} ({used} already scored)",
                      flush=True)
        except Exception as e:
            print(f"  could not resume ({type(e).__name__}), starting over",
                  flush=True)
            start, used = 0, 0

    def apply(sig, idx, ratio):
        t = torch.from_numpy(np.ascontiguousarray(sig))[None, None].to(dev)
        y = dist(t, attack_choice=idx, ratio=ratio)
        if y.dim() == 3:
            y = y.squeeze(1)
        y = y[0].detach().cpu().numpy().astype(np.float32)
        if y.shape[-1] != sig.shape[-1]:  # codecs/resamplers can shift length
            k = min(y.shape[-1], sig.shape[-1])
            y = y[:k]
        return np.ascontiguousarray(y)

    for i, f in enumerate(clips):
        if i < lo or i >= hi:
            continue
        if i < start:
            continue
        try:
            # Clip-indexed draws: every method gets the same held-out RIRs
            # and the same delays on clip i, across shards and resumes.
            dist.reseed(i)
            x = load(f, m.sr)
            y, msg = m.embed(x, rng)
            if y is None:
                continue
            neg_msg = m.random_msg(rng)  # independent null message, native format
            # Score all distortions of a clip before storing any of them, so
            # that a failure partway through cannot break the positive/negative
            # pairing that the clip-level bootstrap relies on.
            p_i, n_i = {}, {}
            for nm, idx, ratio in active:
                if args.suite == "paper":
                    p_i[nm] = m.decode(pa.apply(nm, y), msg)
                    n_i[nm] = m.decode(pa.apply(nm, x), neg_msg)
                else:
                    p_i[nm] = m.decode(apply(y, idx, ratio), msg)
                    n_i[nm] = m.decode(apply(x, idx, ratio), neg_msg)
            for nm in p_i:
                pos[nm].append(p_i[nm])
                neg[nm].append(n_i[nm])
            used += 1
        except Exception as e:
            print(f"  clip {i} failed: {type(e).__name__}: {str(e)[:90]}", flush=True)
        # Release cached GPU blocks every 10 clips; checkpoint every 50.
        if (i + 1) % 10 == 0:
            torch.cuda.empty_cache()
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(clips)} ({used} used)", flush=True)
            # Checkpoint. The clip order is shuffled, so the clips scored so
            # far are a uniform random sample of the corpus.
            save(args.out, m, args.dataset, names, pos, neg, used,
                 done=False, scanned=i + 1)
            torch.cuda.empty_cache()

    save(args.out, m, args.dataset, names, pos, neg, used,
         done=True, scanned=len(clips))


if __name__ == "__main__":
    main()
