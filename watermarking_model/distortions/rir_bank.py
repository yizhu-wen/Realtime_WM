"""Room impulse responses for the telephony channel, as causal filters.

One loader for training and evaluation so both see RIRs prepared the same way:
mono, resampled to the caller's rate, trimmed to start at the direct-path onset
(so `h[0]` is the first arrival and the filter is causal with no bulk delay),
cut to `max_seconds`, and L2-normalised.

A bank is named either by a directory (every .wav under it) or by a manifest: a
text file of paths, one per line, relative to `root`. Manifests are how the
train/test split is pinned -- see config/rirs/README.md.
"""

import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_BANK_CACHE: Dict[Tuple[str, str, int, float], List[torch.Tensor]] = {}


def list_rir_files(spec: str, root: Optional[str] = None) -> List[str]:
    """Resolve a directory or a manifest file to a sorted list of wav paths."""
    if os.path.isdir(spec):
        files = sorted(glob.glob(os.path.join(spec, "**", "*.wav"), recursive=True))
    elif os.path.isfile(spec):
        base = root if root is not None else os.path.dirname(os.path.abspath(spec))
        files = []
        for line in open(spec):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            files.append(line if os.path.isabs(line) else os.path.join(base, line))
    else:
        raise FileNotFoundError(f"RIR spec not found: {spec}")
    if not files:
        raise RuntimeError(f"no RIR wavs resolved from {spec}")
    return files


def prepare_rir(h: np.ndarray, sr: int, target_sr: int, max_seconds: float = 0.30,
                onset_rel: float = 0.1) -> Optional[torch.Tensor]:
    """Mono RIR at `sr` -> causal, trimmed, unit-energy 1-D tensor at `target_sr`.

    The onset is the first sample reaching `onset_rel` of the peak magnitude.
    Cutting there removes the propagation delay (which is only a time shift)
    while keeping the rise of the direct path, which cutting at the peak itself
    would discard.
    """
    h = np.asarray(h, dtype=np.float64)
    if h.ndim > 1:
        h = h[:, 0]
    if sr != target_sr:
        import scipy.signal as ss
        from math import gcd

        g = gcd(int(sr), int(target_sr))
        h = ss.resample_poly(h, target_sr // g, sr // g)
    peak = float(np.max(np.abs(h))) if h.size else 0.0
    if not np.isfinite(peak) or peak <= 0:
        return None
    onset = int(np.argmax(np.abs(h) >= onset_rel * peak))
    h = h[onset : onset + int(max_seconds * target_sr)]
    norm = float(np.linalg.norm(h))
    if norm <= 0:
        return None
    return torch.from_numpy((h / norm).astype(np.float32))


def load_rir_bank(spec: str, target_sr: int, root: Optional[str] = None,
                  max_seconds: float = 0.30) -> List[torch.Tensor]:
    """Load and prepare every RIR named by `spec`. Cached per (spec, rate)."""
    key = (os.path.abspath(spec), root or "", int(target_sr), float(max_seconds))
    if key in _BANK_CACHE:
        return _BANK_CACHE[key]
    import soundfile as sf

    bank, bad = [], 0
    for f in list_rir_files(spec, root):
        try:
            a, sr = sf.read(f, dtype="float32", always_2d=True)
        except Exception:
            bad += 1
            continue
        h = prepare_rir(a[:, 0], sr, target_sr, max_seconds)
        if h is None:
            bad += 1
            continue
        bank.append(h)
    if not bank:
        raise RuntimeError(f"no usable RIRs in {spec}")
    if bad:
        print(f"rir_bank: skipped {bad} unreadable/empty files in {spec}", flush=True)
    _BANK_CACHE[key] = bank
    return bank


def stack_bank(bank: List[torch.Tensor]) -> torch.Tensor:
    """Zero-pad a bank to one [K, Lmax] tensor so a batch can index it.

    Trailing zeros do not change a causal convolution truncated to the input
    length, so padding is free.
    """
    L = max(h.shape[-1] for h in bank)
    out = torch.zeros(len(bank), L)
    for i, h in enumerate(bank):
        out[i, : h.shape[-1]] = h
    return out


def sample_rir(bank: List[torch.Tensor], rng: Optional[np.random.Generator] = None
               ) -> torch.Tensor:
    """One RIR from the bank. Pass a seeded generator for a reproducible draw."""
    i = int(rng.integers(0, len(bank))) if rng is not None else int(
        torch.randint(0, len(bank), (1,)))
    return bank[i]
