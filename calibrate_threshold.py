import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

from evaluate_external import CKPT_RE, parse_experiment, predict
from src.data.dataset import build_path_map


def ens_probs(tag, base, ckpts, model_name, img_size, prep, paths, labels, out_dir, device, bs, workers):
    seed_probs = []
    for seed, ckpt in ckpts:
        cache = os.path.join(out_dir, f"{tag}_{base}_seed{seed}_probs.npy")
        if os.path.exists(cache):
            p = np.load(cache)
        else:
            p = predict(ckpt, model_name, img_size, prep, paths, labels, device, bs, workers)
            np.save(cache, p)
        print(f"  {tag} seed {seed}: gotovo")
        seed_probs.append(p)
    return np.mean(seed_probs, axis=0)


def apply_T(probs, T):
    logit = np.log(np.clip(probs, 1e-8, 1)) / T
    logit -= logit.max(1, keepdims=True)
    e = np.exp(logit)
    return e / e.sum(1, keepdims=True)


def nll(probs, y):
    return -np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-8, 1)))


def ece(probs, y, bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            tot += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(tot)


def sens_spec(y_ref, p_ref, t):
    pred = p_ref >= t
    return (pred & y_ref).sum() / y_ref.sum(), (~pred & ~y_ref).sum() / (~y_ref).sum()


def boot_ci(y_ref, p_ref, t, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    se, sp = [], []
    for _ in range(n):
        i = rng.integers(0, len(y_ref), len(y_ref))
        if y_ref[i].sum() and (~y_ref[i]).sum():
            a, b = sens_spec(y_ref[i], p_ref[i], t)
            se.append(a); sp.append(b)
    q = lambda v: (round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3))
    return q(se), q(sp)


def choose_thresholds(y_ref, p_ref, target_sens):
    ts = np.unique(np.concatenate([[0.0, 1.0], p_ref]))
    rows = [(t, *sens_spec(y_ref, p_ref, t)) for t in ts]
    youden = max(rows, key=lambda r: r[1] + r[2] - 1)[0]
    ok = [r for r in rows if r[1] >= target_sens]
    sens_t = max(ok, key=lambda r: (r[2], r[0]))[0] if ok else youden  # max specificnost uz sens >= cilj
    return {"youden": float(youden), f"sens>={target_sens}": float(sens_t)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="effnet_b0_ddr_512")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--ddr_dir", required=True)
    ap.add_argument("--splits_csv", default="splits/ddr_splits.csv")
    ap.add_argument("--messidor_dir", required=True)
    ap.add_argument("--messidor_csv", required=True)
    ap.add_argument("--out_dir", default="results_external")
    ap.add_argument("--target_sens", type=float, default=0.90)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name, img_size, prep = parse_experiment(args.base)
    ckpts = []
    for p in sorted(glob.glob(os.path.join(args.ckpt_dir, f"{args.base}_seed*_best.pth"))):
        m = CKPT_RE.match(os.path.basename(p))
        if m and m.group("base") == args.base:
            ckpts.append((int(m.group("seed")), p))
    if not ckpts:
        raise SystemExit(f"Nema checkpointa za {args.base}")
    print("Seedovi:", [s for s, _ in ckpts], "| uređaj:", device)

    splits = pd.read_csv(args.splits_csv)
    ddr_map = build_path_map(args.ddr_dir, "ddr")
    data = {}
    for name in ["val", "test"]:
        d = splits[splits["split"] == name].reset_index(drop=True)
        d = d[d["filename"].isin(ddr_map)].reset_index(drop=True)
        print(f"DDR {name}: {len(d)} slika")
        paths = [ddr_map[f] for f in d["filename"]]
        y = d["diagnosis"].astype(int).values
        pr = ens_probs(f"ddr_{name}", args.base, ckpts, model_name, img_size, prep, paths, y,
                       args.out_dir, device, args.batch_size, args.num_workers)
        data[f"ddr_{name}"] = (y, pr)

    mmap = build_path_map(args.messidor_dir, "ddr")
    md = pd.read_csv(args.messidor_csv)
    md = md[md["id_code"].isin(mmap)].reset_index(drop=True)
    ym = md["diagnosis"].astype(int).values
    pm = ens_probs("messidor_ddr", args.base, ckpts, model_name, img_size, prep,
                   [mmap[k] for k in md["id_code"]], ym, args.out_dir, device,
                   args.batch_size, args.num_workers)
    data["messidor"] = (ym, pm)

    # 1) temperature scaling na DDR val
    yv, pv = data["ddr_val"]
    T = float(minimize_scalar(lambda t: nll(apply_T(pv, t), yv), bounds=(0.1, 10), method="bounded").x)
    print(f"\nTemperatura T = {T:.3f} (NLL val: {nll(pv, yv):.4f} -> {nll(apply_T(pv, T), yv):.4f})")

    # 2) pragovi na DDR val (kalibrirane vjerovatnoce)
    pv_ref = apply_T(pv, T)[:, 2:].sum(1)
    thresholds = {"argmax(0.5)": 0.5, **choose_thresholds(yv >= 2, pv_ref, args.target_sens)}
    print("Pragovi (izabrani na DDR val):", {k: round(v, 4) for k, v in thresholds.items()})

    # 3) primjena na val/test/messidor
    rows = []
    for name, (y, p) in data.items():
        pc = apply_T(p, T)
        yr, pr = y >= 2, pc[:, 2:].sum(1)
        for tname, t in thresholds.items():
            se, sp = sens_spec(yr, pr, t)
            (sl, sh), (pl, ph) = boot_ci(yr, pr, t)
            rows.append({"skup": name, "n": len(y), "prag_naziv": tname, "prag": round(t, 4),
                         "ref_sens": round(float(se), 4), "ref_sens_ci": [sl, sh],
                         "ref_spec": round(float(sp), 4), "ref_spec_ci": [pl, ph],
                         "ref_auc": round(float(roc_auc_score(yr, pr)), 4),
                         "ECE_prije": round(ece(p, y), 4), "ECE_poslije": round(ece(pc, y), 4),
                         "QWK_argmax_kalibr": round(float(cohen_kappa_score(y, pc.argmax(1), weights="quadratic")), 4),
                         "macroF1_argmax_kalibr": round(float(f1_score(y, pc.argmax(1), average="macro", zero_division=0)), 4)})
    out = pd.DataFrame(rows)
    path = os.path.join(args.out_dir, f"calibration_threshold_{args.base}.csv")
    out.to_csv(path, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(out[["skup", "prag_naziv", "prag", "ref_sens", "ref_spec", "ref_auc", "ECE_prije", "ECE_poslije"]].to_string(index=False))
    print("\nSnimljeno u", path, f"| T={T:.3f}")


if __name__ == "__main__":
    main()
