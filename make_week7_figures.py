"""
Grafikoni za sedmu sedmicu iz već sačuvanih vjerovatnoća (bez checkpointa i bez slika):
  1) fig_week7_roc_referable.png  - ROC (referable) za DDR test i Messidor + radne tačke
  2) fig_week7_reliability.png    - dijagram kalibracije prije/poslije temperature scalinga

Pokretanje (iz korijena repozitorija):
  python make_week7_figures.py --splits_csv splits/ddr_splits.csv \
      --messidor_csv data/messidor-2/messidor_data.csv --out_dir results_external --T 1.525
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_curve, roc_auc_score

BASE = "effnet_b0_ddr_512"
SEEDS = (42, 123, 456)


def dec(x, nd=3):
    """Broj sa decimalnim zarezom."""
    return f"{x:.{nd}f}".replace(".", ",")


def comma_axes(*axes):
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    for ax in axes:
        ax.xaxis.set_major_formatter(f)
        ax.yaxis.set_major_formatter(f)


def ens(out_dir, tag):
    return np.mean([np.load(os.path.join(out_dir, f"{tag}_{BASE}_seed{s}_probs.npy")) for s in SEEDS], 0)


def scale(p, T):
    l = np.log(np.clip(p, 1e-8, 1)) / T
    l -= l.max(1, keepdims=True)
    e = np.exp(l)
    return e / e.sum(1, keepdims=True)


def reliability(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ws = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 10:
            xs.append(conf[m].mean()); ys.append((pred[m] == y[m]).mean()); ws.append(m.sum())
    return xs, ys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_csv", default="splits/ddr_splits.csv")
    ap.add_argument("--messidor_csv", required=True)
    ap.add_argument("--out_dir", default="results_external")
    ap.add_argument("--T", type=float, default=1.525)
    ap.add_argument("--youden", type=float, default=0.3847)
    args = ap.parse_args()

    s = pd.read_csv(args.splits_csv)
    md = pd.read_csv(os.path.join(args.out_dir, f"messidor_ddr_{BASE}_ensemble_preds.csv"))
    data = {
        "DDR test": (s[s.split == "test"].diagnosis.values, ens(args.out_dir, "ddr_test")),
        "Messidor-2": (md["diagnosis"].values, ens(args.out_dir, "messidor_ddr")),
    }

    # ROC
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for (name, (y, p)), col in zip(data.items(), ["#1f77b4", "#d62728"]):
        pr = scale(p, args.T)[:, 2:].sum(1); r = y >= 2
        fpr, tpr, _ = roc_curve(r, pr)
        ax.plot(fpr, tpr, color=col, label=f"{name} (AUC {dec(roc_auc_score(r, pr))})")
        for t, mk in [(0.5, "o"), (args.youden, "s")]:
            pred = pr >= t
            ax.plot(1 - (~pred & ~r).sum() / (~r).sum(), (pred & r).sum() / r.sum(),
                    mk, color=col, markersize=7, markeredgecolor="k")
    ax.plot([], [], "ko", label="prag 0,5"); ax.plot([], [], "ks", label=f"Youden {dec(args.youden)}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
    ax.set_xlabel("1 - specifičnost"); ax.set_ylabel("Osjetljivost")
    ax.set_title("EffNet-B0 DDR 512, referable DR (klase 2-4)"); ax.legend(loc="lower right")
    comma_axes(ax)
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "fig_week7_roc_referable.png"), dpi=200)

    # kalibracija
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, (name, (y, p)) in zip(axs, data.items()):
        for lab, pp, col in [("prije", p, "#d62728"), (f"poslije (T={dec(args.T)})", scale(p, args.T), "#2ca02c")]:
            x, yy = reliability(pp, y)
            ax.plot(x, yy, "o-", color=col, label=lab)
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=0.8)
        ax.set_title(name); ax.set_xlabel("Pouzdanost modela (max vjerovatnoća)"); ax.legend(loc="upper left")
    axs[0].set_ylabel("Stvarna tačnost")
    comma_axes(*axs)
    fig.tight_layout(); fig.savefig(os.path.join(args.out_dir, "fig_week7_reliability.png"), dpi=200)
    print("Snimljeno: fig_week7_roc_referable.png, fig_week7_reliability.png")


if __name__ == "__main__":
    main()
