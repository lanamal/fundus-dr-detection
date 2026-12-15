import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from src.data.dataset import build_path_map, get_transforms
from src.data.preprocessing import apply_preprocessing
from src.eval.metrics import compute_metrics, save_confusion_matrix_plot
from src.models.factory import build_model

from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

CKPT_RE = re.compile(r"^(?P<base>.+)_seed(?P<seed>\d+)_best\.pth$")


def parse_experiment(base: str):
    """Iz imena eksperimenta izvlači arhitekturu, rezoluciju i predobradu."""
    if base.startswith("effnet_b0"):
        model_name = "efficientnet_b0"
    elif base.startswith("resnet50"):
        model_name = "resnet50"
    elif base.startswith("swin_tiny"):
        model_name = "swin_tiny_patch4_window7_224"
    else:
        raise ValueError(f"Nepoznata arhitektura u imenu: {base}")
    m = re.search(r"_(224|384|512)(?:_|$)", base)
    img_size = int(m.group(1)) if m else 224  # kaggle modeli su 224
    if "ben_graham" in base:
        prep = "ben_graham"
    elif "clahe" in base:
        prep = "clahe"
    else:
        prep = "none"
    return model_name, img_size, prep


class ImageDS(Dataset):
    def __init__(self, paths, labels, img_size, preprocessing):
        self.paths, self.labels = paths, labels
        self.img_size, self.prep = img_size, preprocessing
        self.tf = get_transforms(img_size)[1]  # isto kao val/test: resize + normalizacija

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = np.array(im.convert("RGB"))
        # slike su vec isjecene; samo resize (+ ben_graham/clahe ako ga model traži)
        if self.prep != "none" or img.shape[0] != self.img_size:
            img = apply_preprocessing(img, method=self.prep, crop_borders=False,
                                      target_size=self.img_size)
        x = self.tf(image=img)["image"]
        return x, int(self.labels[i])


@torch.no_grad()
def predict(ckpt_path, model_name, img_size, prep, paths, labels, device, bs, workers):
    model = build_model(model_name, num_classes=5, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    dl = DataLoader(ImageDS(paths, labels, img_size, prep), batch_size=bs,
                    shuffle=False, num_workers=workers)
    out = []
    for x, _ in dl:
        out.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
    return np.concatenate(out)


def bootstrap_ci(y_true, probs, n_boot=1000, seed=0, threshold=None):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    res = {"qwk": [], "macro_f1": [], "ref_sens": [], "ref_spec": [], "ref_auc": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, pr = y_true[idx], probs[idx]
        yp = pr.argmax(1)
        res["qwk"].append(cohen_kappa_score(yt, yp, weights="quadratic"))
        res["macro_f1"].append(f1_score(yt, yp, average="macro", zero_division=0))
        ref_t = yt >= 2
        pref = pr[:, 2:].sum(1)
        ref_p = (pref >= threshold) if threshold is not None else (yp >= 2)
        if ref_t.sum() and (~ref_t).sum():
            res["ref_sens"].append((ref_p & ref_t).sum() / ref_t.sum())
            res["ref_spec"].append((~ref_p & ~ref_t).sum() / (~ref_t).sum())
            res["ref_auc"].append(roc_auc_score(ref_t, pref))
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in res.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["messidor", "folder"], required=True)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--labels_csv", default=None)
    ap.add_argument("--out_dir", default="results_external")
    ap.add_argument("--dataset_tag", default=None, help="prefiks za izlazne fajlove")
    ap.add_argument("--only", nargs="*", default=None,
                    help="npr. --only effnet_b0_ddr_512 (filtrira po bazi imena)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=0)  # 0 je najsigurnije na Windowsu
    ap.add_argument("--ref_threshold", type=float, default=None,
                    help="prag za P(klase 2-4); ako nije zadan koristi se argmax")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tag = args.dataset_tag or args.mode
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Uređaj:", device)

    path_map = build_path_map(args.images_dir, "ddr")  # kljuc = ime fajla sa ekstenzijom
    if args.mode == "messidor":
        df = pd.read_csv(args.labels_csv)
        df = df[df["id_code"].isin(path_map)].reset_index(drop=True)
        paths = [path_map[k] for k in df["id_code"]]
        labels = df["diagnosis"].astype(int).values
        print(f"Messidor-2: {len(df)} slika | distribucija: "
              f"{np.bincount(labels, minlength=5).tolist()}")
    else:
        names = sorted(path_map)
        paths = [path_map[k] for k in names]
        labels = np.zeros(len(paths), dtype=int)
        df = pd.DataFrame({"id_code": names})
        print(f"Folder: {len(paths)} slika (bez oznaka)")

    # grupisanje checkpointa po bazi eksperimenta
    groups = {}
    for p in sorted(glob.glob(os.path.join(args.ckpt_dir, "*_best.pth"))):
        m = CKPT_RE.match(os.path.basename(p))
        if not m:
            continue
        base = m.group("base")
        if args.only and base not in args.only:
            continue
        groups.setdefault(base, []).append((int(m.group("seed")), p))
    if not groups:
        raise SystemExit("Nema checkpointa u --ckpt_dir (traži *_seed<N>_best.pth).")

    summary_rows = []
    for base, items in groups.items():
        model_name, img_size, prep = parse_experiment(base)
        print(f"\n=== {base} ({model_name}, {img_size}px, prep={prep}), seedovi: "
              f"{[s for s, _ in items]}")
        seed_probs = []
        for seed, ckpt in items:
            cache = os.path.join(args.out_dir, f"{tag}_{base}_seed{seed}_probs.npy")
            if os.path.exists(cache):
                probs = np.load(cache)
                print(f"  seed {seed}: učitano iz cache-a")
            else:
                probs = predict(ckpt, model_name, img_size, prep, paths, labels,
                                device, args.batch_size, args.num_workers)
                np.save(cache, probs)
                print(f"  seed {seed}: gotovo")
            seed_probs.append(probs)
        ens = np.mean(seed_probs, axis=0)

        pred_df = df.copy()
        for c in range(5):
            pred_df[f"p{c}"] = ens[:, c]
        pred_df["y_pred"] = ens.argmax(1)
        pred_df["p_referable"] = ens[:, 2:].sum(1)
        pred_df.to_csv(os.path.join(args.out_dir, f"{tag}_{base}_ensemble_preds.csv"),
                       index=False)

        if args.mode == "folder":
            print(pred_df[["id_code", "y_pred", "p_referable"]].to_string(index=False))
            continue

        # metrike po seedu (mean ± std) i za ansambl (sa bootstrap CI)
        per_seed = [compute_metrics(labels, p.argmax(1), p) for p in seed_probs]
        def ms(f):
            v = np.array([f(m) for m in per_seed]); return v.mean(), v.std()
        ens_m = compute_metrics(labels, ens.argmax(1), ens)
        ci = bootstrap_ci(labels, ens, threshold=args.ref_threshold)
        thr_note = ""
        if args.ref_threshold is not None:
            ref_t = labels >= 2
            ref_p = ens[:, 2:].sum(1) >= args.ref_threshold
            ens_m["referable_dr"]["sensitivity"] = float((ref_p & ref_t).sum() / ref_t.sum())
            ens_m["referable_dr"]["specificity"] = float((~ref_p & ~ref_t).sum() / (~ref_t).sum())
            thr_note = f" (prag {args.ref_threshold})"

        q_m, q_s = ms(lambda m: m["qwk"]); f_m, f_s = ms(lambda m: m["macro_f1"])
        row = {
            "experiment": base, "n_seeds": len(items), "n_images": len(labels),
            "qwk_seed_mean": round(q_m, 4), "qwk_seed_std": round(q_s, 4),
            "macro_f1_seed_mean": round(f_m, 4), "macro_f1_seed_std": round(f_s, 4),
            "ens_qwk": ens_m["qwk"],
            "ens_qwk_ci_lo": round(ci["qwk"][0], 4), "ens_qwk_ci_hi": round(ci["qwk"][1], 4),
            "ens_macro_f1": ens_m["macro_f1"],
            "ens_macro_f1_ci_lo": round(ci["macro_f1"][0], 4),
            "ens_macro_f1_ci_hi": round(ci["macro_f1"][1], 4),
            "ens_accuracy": ens_m["accuracy"],
            "ref_sens": round(ens_m["referable_dr"]["sensitivity"], 4),
            "ref_spec": round(ens_m["referable_dr"]["specificity"], 4),
            "ref_auc": ens_m["referable_dr"]["roc_auc"],
            "ref_sens_ci": [round(x, 4) for x in ci.get("ref_sens", (None, None))],
            "ref_spec_ci": [round(x, 4) for x in ci.get("ref_spec", (None, None))],
            "never_predicted": ens_m["pratt_check"]["never_predicted_classes"],
        }
        summary_rows.append(row)
        save_confusion_matrix_plot(
            ens_m["confusion_matrix"],
            os.path.join(args.out_dir, f"{tag}_{base}_ensemble_cm.png"),
            title=f"{base} -> {tag} (ansambl){thr_note}")
        print(f"  ansambl QWK={ens_m['qwk']} [{ci['qwk'][0]:.3f}, {ci['qwk'][1]:.3f}] | "
              f"macroF1={ens_m['macro_f1']} | ref sens={row['ref_sens']} spec={row['ref_spec']}")

    if summary_rows:
        out = os.path.join(args.out_dir, f"{tag}_summary.csv")
        pd.DataFrame(summary_rows).to_csv(out, index=False)
        print("\nSažetak snimljen u", out)


if __name__ == "__main__":
    main()
