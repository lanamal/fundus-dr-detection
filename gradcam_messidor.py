import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

BASE = "effnet_b0_ddr_512"
SEEDS = (42, 123, 456)
IMG_SIZE = 512

# (stvarna klasa, predviđena klasa, opis)
GROUPS = [
    (0, 0, "ispravno: bez DR"),
    (2, 2, "ispravno: umjerena"),
    (3, 3, "ispravno: teška"),
    (4, 4, "ispravno: proliferativna"),
    (2, 1, "propuštena umjerena (pred. 1)"),
    (3, 2, "teška podcijenjena kao umjerena"),
    (4, 2, "proliferativna podcijenjena kao umjerena"),
    (0, 2, "lažni alarm (pred. umjerena)"),
]


def select_examples(df, n_per_group, seed):
    """Slučajan izbor po grupi (true, pred); vraća DataFrame sa kolonom 'group'."""
    rows = []
    for gi, (t, p, desc) in enumerate(GROUPS):
        sub = df[(df["diagnosis"] == t) & (df["y_pred"] == p)]
        k = min(n_per_group, len(sub))
        if k == 0:
            continue
        # stalna permutacija po grupi: veći n samo proširuje isti niz slika
        order = np.random.default_rng(seed * 1000 + gi).permutation(len(sub))
        pick = sub.iloc[order[:k]].copy()
        pick["group"] = f"{t}to{p}"
        pick["group_desc"] = desc
        rows.append(pick)
    return pd.concat(rows, ignore_index=True)


def normalize_cam(cam):
    cam = np.maximum(cam, 0)
    mx = cam.max()
    return cam / mx if mx > 0 else cam


def overlay(img, cam, alpha=0.45):
    """img: HxWx3 uint8; cam: HxW 0-1 (već na veličini slike)."""
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    return np.clip((1 - alpha) * (img / 255.0) + alpha * heat, 0, 1)


def make_group_figure(group_df, cams, imgs, out_path, title_suffix=""):
    n = len(group_df)
    fig, axs = plt.subplots(2, n, figsize=(3.6 * n, 7.4), squeeze=False)
    for j, (_, r) in enumerate(group_df.iterrows()):
        axs[0, j].imshow(imgs[j]); axs[0, j].axis("off")
        axs[0, j].set_title(f"{r['id_code']}\nstvarna {int(r['diagnosis'])}, pred. {int(r['y_pred'])}"
                            f" | P(ref.) = {r['p_referable']:.2f}".replace("0.", "0,").replace("1.00", "1,00"),
                            fontsize=8)
        axs[1, j].imshow(overlay(imgs[j], cams[j])); axs[1, j].axis("off")
    fig.suptitle(group_df["group_desc"].iloc[0] + title_suffix, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def compute_cam(models, x, target_class, device):
    """Grad-CAM uprosječen preko modela. x: tensor 1x3xHxW. Vraća HxW (0-1)."""
    import torch
    import torch.nn.functional as F

    cams = []
    for model in models:
        store = {}

        def hook(_, __, out):
            store["a"] = out

        h = model.bn2.register_forward_hook(hook)
        with torch.enable_grad():
            logits = model(x.to(device))
            acts = store["a"]
            grad = torch.autograd.grad(logits[0, target_class], acts)[0]
        h.remove()
        w = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cams.append(normalize_cam(cam[0, 0].detach().cpu().numpy()))
    return normalize_cam(np.mean(cams, axis=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--preds_csv", default=f"results_external/messidor_ddr_{BASE}_ensemble_preds.csv")
    ap.add_argument("--out_dir", default="results_gradcam")
    ap.add_argument("--n_per_group", type=int, default=3)
    ap.add_argument("--per_figure", type=int, default=4, help="najviše slika u jednom fajlu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from src.data.dataset import build_path_map, get_transforms
    from src.models.factory import build_model

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.preds_csv)
    sel = select_examples(df, args.n_per_group, args.seed)
    sel.to_csv(os.path.join(args.out_dir, "gradcam_selected.csv"), index=False)
    print(f"Izabrano {len(sel)} slika u {sel['group'].nunique()} grupa:")
    print(sel.groupby("group").size().to_string())

    models = []
    for s in SEEDS:
        m = build_model("efficientnet_b0", num_classes=5, pretrained=False).to(device)
        m.load_state_dict(torch.load(os.path.join(args.ckpt_dir, f"{BASE}_seed{s}_best.pth"), map_location=device))
        m.eval()
        models.append(m)

    path_map = build_path_map(args.images_dir, "ddr")
    tf = get_transforms(IMG_SIZE)[1]
    for g, gdf in sel.groupby("group", sort=False):
        imgs, cams = [], []
        for _, r in gdf.iterrows():
            with Image.open(path_map[r["id_code"]]) as im:
                img = np.array(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
            x = tf(image=img)["image"].unsqueeze(0)
            cams.append(compute_cam(models, x, int(r["y_pred"]), device))
            imgs.append(img)
        # po --per_figure slika u jednom fajlu, da slike ostanu čitljive
        k = args.per_figure
        parts = [(i, i + k) for i in range(0, len(gdf), k)]
        for pi, (a, b) in enumerate(parts, 1):
            name = f"gradcam_{g}.png" if len(parts) == 1 else f"gradcam_{g}_dio{pi}.png"
            suffix = "" if len(parts) == 1 else f" (dio {pi}/{len(parts)})"
            make_group_figure(gdf.iloc[a:b], cams[a:b], imgs[a:b], os.path.join(args.out_dir, name), suffix)
            print("Snimljeno:", name)


if __name__ == "__main__":
    main()
