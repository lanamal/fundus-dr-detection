import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

BASE = "effnet_b0_ddr_512"
SEEDS = (42, 123, 456)


def load(out_dir, tag):
    return np.mean([np.load(os.path.join(out_dir, f"{tag}_{BASE}_seed{s}_probs.npy")) for s in SEEDS], 0)


def scale(p, T):
    l = np.log(np.clip(p, 1e-8, 1)) / T
    l -= l.max(1, keepdims=True)
    e = np.exp(l)
    return e / e.sum(1, keepdims=True)


def analyse(name, y, p, T):
    pr = p.argmax(1)
    err = pr != y
    diff = np.abs(y - pr)
    r = y >= 2
    ref_pred = pr >= 2
    conf = scale(p, T).max(1)
    cm = confusion_matrix(y, pr, labels=range(5))
    row = {
        "skup": name, "N": len(y), "tacnost": round(float((~err).mean()), 4), "gresaka": int(err.sum()),
        "udio_susjedne_greske": round(float((diff == 1).sum() / err.sum()), 3),
        "greske_2_koraka": int((diff == 2).sum()), "greske_3plus": int((diff >= 3).sum()),
        "podocjena(pred<true)": int((pr < y).sum()), "precjena(pred>true)": int((pr > y).sum()),
        "ref_FN": int((r & ~ref_pred).sum()), "ref_FN_od": int(r.sum()),
        "ref_FP": int((~r & ref_pred).sum()), "ref_FP_od": int((~r).sum()),
        "FN_iz_klase2": int(((y == 2) & (pr < 2)).sum()), "klasa2_ukupno": int((y == 2).sum()),
        "pouzdanost_tacni": round(float(conf[~err].mean()), 3),
        "pouzdanost_pogresni": round(float(conf[err].mean()), 3),
    }
    for c in range(5):
        row[f"recall_klasa{c}"] = round(float(cm[c, c] / cm[c].sum()), 3)
    for lo, hi in [(0, .5), (.5, .7), (.7, .9), (.9, 1.01)]:
        m = (conf >= lo) & (conf < hi)
        row[f"tacnost_pouz_{lo}-{min(hi, 1)}"] = round(float((~err[m]).mean()), 3) if m.any() else None
        row[f"n_pouz_{lo}-{min(hi, 1)}"] = int(m.sum())
    return row


def subset_table(md, prefix):
    """Messidor-2 podijeljen po početku imena fajla (npr. IM*.JPG naspram ostalih). Eksplorativno."""
    from sklearn.metrics import cohen_kappa_score
    rows = []
    for name, m in [(f"{prefix}*", md["id_code"].str.startswith(prefix)), (f"bez {prefix}*", ~md["id_code"].str.startswith(prefix))]:
        g = md[m]
        y, p = g["diagnosis"].values, g["y_pred"].values
        r = y >= 2
        rows.append({
            "podskup": name, "N": len(g), "udio_referable_%": round(100 * r.mean(), 1),
            "tacnost": round(float((y == p).mean()), 3),
            "QWK": round(float(cohen_kappa_score(y, p, weights="quadratic")), 3),
            "ref_sens": round(float(((p >= 2) & r).sum() / r.sum()), 3),
            "ref_spec": round(float((~(p >= 2) & ~r).sum() / (~r).sum()), 3),
            "FN": int(((p < 2) & r).sum()), "FN_od": int(r.sum()),
            "FP": int(((p >= 2) & ~r).sum()), "FP_od": int((~r).sum()),
            "klasa0_pred_2": int(((y == 0) & (p == 2)).sum()),
        })
    return pd.DataFrame(rows).set_index("podskup")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_csv", default="splits/ddr_splits.csv")
    ap.add_argument("--messidor_csv", default=None, help="nije obavezno; oznake se uzimaju i iz ensemble_preds.csv")
    ap.add_argument("--out_dir", default="results_external")
    ap.add_argument("--T", type=float, default=1.525)
    ap.add_argument("--subset_prefix", default="IM", help="početak imena fajla za podjelu Messidor-2 na podskupove")
    args = ap.parse_args()

    s = pd.read_csv(args.splits_csv)
    md = pd.read_csv(os.path.join(args.out_dir, f"messidor_ddr_{BASE}_ensemble_preds.csv"))
    rows = [
        analyse("DDR test", s[s.split == "test"].diagnosis.values, load(args.out_dir, "ddr_test"), args.T),
        analyse("Messidor-2", md["diagnosis"].values, load(args.out_dir, "messidor_ddr"), args.T),
    ]
    out = pd.DataFrame(rows).set_index("skup").T
    path = os.path.join(args.out_dir, "error_analysis_summary.csv")
    out.to_csv(path)
    pd.set_option("display.width", 200)
    print(out.to_string())
    print("\nSnimljeno u", path)

    sub = subset_table(md, args.subset_prefix)
    sub_path = os.path.join(args.out_dir, "error_analysis_messidor_subsets.csv")
    sub.to_csv(sub_path)
    print("\nMessidor-2 po podskupovima imena fajla (eksplorativno):")
    print(sub.to_string())
    print("Snimljeno u", sub_path)


if __name__ == "__main__":
    main()
