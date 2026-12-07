"""Markdown tables from the raw detect_eval scores: mean of the per-corpus
values and the value pooled over all clips, for bit accuracy, AUC and TPR at
exactly 1% FPR (randomised threshold, one per method, as in detect_report.py).

    python summarize_report.py --in results/detect_causal
    python summarize_report.py --in results/detect_paper --extra_rows pink_noise
"""
import argparse

import numpy as np
from sklearn.metrics import roc_auc_score

import detect_report as R


def stats(pos, neg, n_bits, rand):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return (float(np.mean(pos) / n_bits), float(roc_auc_score(y, np.r_[pos, neg])),
            float(R.apply_randomized(pos, *rand)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", required=True)
    ap.add_argument("--extra_rows", nargs="*", default=[])
    ap.add_argument("--mode", choices=["mean", "pooled", "both"], default="both")
    args = ap.parse_args()
    rows = R.select_rows(args.indir, args.extra_rows)
    data = R.load(args.indir)
    order = [m for m in R.METHODS if m in data]
    out = {}
    for m in order:
        byds = data[m]
        n_bits = next(iter(byds.values()))["n_bits"]
        pooled_neg = np.concatenate([v["neg"][k] for v in byds.values()
                                     for _, k in rows if k in v["neg"]])
        rand = R.calibrate_randomized(pooled_neg, n_bits)
        for _, k in rows:
            dss = [d for d in byds if k in byds[d]["pos"]]
            if not dss:
                continue
            per = [stats(byds[d]["pos"][k], byds[d]["neg"][k], n_bits, rand) for d in dss]
            pos = np.concatenate([byds[d]["pos"][k] for d in dss])
            neg = np.concatenate([byds[d]["neg"][k] for d in dss])
            out[m, k] = dict(mean=tuple(np.mean(per, axis=0)),
                             pooled=stats(pos, neg, n_bits, rand),
                             n=len(pos), nds=len(dss))
    for mode in (["mean", "pooled"] if args.mode == "both" else [args.mode]):
        title = ("mean of per-corpus values" if mode == "mean"
                 else "pooled over all clips")
        print(f"\n### {title}: Acc % / AUC / TPR at exactly 1% FPR\n")
        print("| Distortion | " + " | ".join(order) + " |")
        print("|---|" + "---|" * len(order))
        for name, k in rows:
            cells = []
            for m in order:
                if (m, k) not in out:
                    cells.append("n/a")
                    continue
                a, u, t = out[m, k][mode]
                cells.append(f"{a * 100:.1f} / {u:.3f} / {t:.3f}")
            print(f"| {name} | " + " | ".join(cells) + " |")
        print("\nclips: " + "; ".join(
            f"{m} {out[m, rows[0][1]]['n']} ({out[m, rows[0][1]]['nds']} corpora)"
            for m in order if (m, rows[0][1]) in out))


if __name__ == "__main__":
    main()
