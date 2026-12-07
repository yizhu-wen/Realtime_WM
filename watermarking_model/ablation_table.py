"""Ablation table on one corpus from detect_eval / imperceptibility outputs.

Each run is a folder holding detect/, detect_causal/ and imp/ with
RTSW_<dataset>.npz inside (the layout of results/ and results/abl/<name>).
Per run the decision threshold is calibrated once, on the negatives of all
listed rows pooled, for exactly 1% FPR (randomised), as in detect_report.py.

    python ablation_table.py --runs "full=results" \
        "no telephony=results/abl/no_telephony" \
        "no freq. repetition=results/abl/no_freq_repeat"
"""
import argparse
import os

import numpy as np
from sklearn.metrics import roc_auc_score

import detect_report as R

ROWS = [  # (label, suite folder, key)
    ("Clean", "detect", "none"),
    ("Low-pass 4 kHz", "detect", "low_pass_4k"),
    ("High-pass 500 Hz", "detect", "high_pass_500"),
    ("Resample 8 kHz", "detect", "resample_8k"),
    ("Noise suppression", "detect", "noise_suppression"),
    ("White noise (10 dB)", "detect", "gaussian_noise_20"),
    ("Causal VOiCES", "detect_causal", "phone_causal_voices"),
    ("Held-out causal RIRs", "detect_causal", "phone_causal_unseen"),
    ("Held-out RIRs + delay", "detect_causal", "phone_causal_unseen_dly"),
    ("Random delay", "detect_causal", "random_delay"),
    ("Opus 12k", "detect_causal", "opus_12k_nb"),
    ("G.711", "detect_causal", "g711_mulaw"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="label=folder")
    ap.add_argument("--dataset", default="LibriSpeech-dev")
    args = ap.parse_args()
    runs = [r.split("=", 1) for r in args.runs]
    cols, imps, ns = {}, {}, {}
    for label, d in runs:
        z = {s: np.load(os.path.join(d, s, f"RTSW_{args.dataset}.npz"))
             for s in ("detect", "detect_causal")}
        n_bits = int(z["detect"]["n_bits"])
        rand = R.calibrate_randomized(
            np.concatenate([z[s][f"neg_{k}"] for _, s, k in ROWS]), n_bits)
        for name, s, k in ROWS:
            pos, neg = z[s][f"pos_{k}"], z[s][f"neg_{k}"]
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            cols[label, name] = (np.mean(pos) / n_bits * 100,
                                 roc_auc_score(y, np.r_[pos, neg]),
                                 R.apply_randomized(pos, *rand))
        i = np.load(os.path.join(d, "imp", f"RTSW_{args.dataset}.npz"))
        imps[label] = (float(np.mean(i["snr"])), float(np.nanmean(i["pesq"])))
        ns[label] = len(z["detect"]["pos_none"])
    labels = [l for l, _ in runs]
    print(f"{args.dataset}: bit accuracy % / AUC / TPR at exactly 1% FPR\n")
    print("| | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    for name, _, _ in ROWS:
        print(f"| {name} | " + " | ".join(
            "{:.1f} / {:.3f} / {:.3f}".format(*cols[l, name]) for l in labels) + " |")
    print("| SNR (dB) | " + " | ".join(f"{imps[l][0]:.2f}" for l in labels) + " |")
    print("| PESQ | " + " | ".join(f"{imps[l][1]:.3f}" for l in labels) + " |")
    print("| clips | " + " | ".join(str(ns[l]) for l in labels) + " |")


if __name__ == "__main__":
    main()
