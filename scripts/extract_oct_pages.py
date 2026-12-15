import argparse
import os

import numpy as np
import pypdfium2 as pdfium
from PIL import Image


def orange_bbox(img: Image.Image, min_frac: float = 0.05):
    hsv = np.array(img.convert("HSV")).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (h >= 5) & (h <= 28) & (s >= 110) & (v >= 70)
    rows = np.where(mask.sum(axis=1) > mask.shape[1] * min_frac * 0.2)[0]
    cols = np.where(mask.sum(axis=0) > mask.shape[0] * min_frac * 0.2)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return cols.min(), rows.min(), cols.max() + 1, rows.max() + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", default="data/oct_crops")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "pages"), exist_ok=True)
    pdf = pdfium.PdfDocument(args.pdf)
    for i in range(len(pdf)):
        page = pdf[i].render(scale=args.dpi / 72).to_pil().convert("RGB")
        page = page.rotate(180)  # stranice su skenirane naopačke
        page.save(os.path.join(args.out, "pages", f"oct_{i+1:02d}_page.png"))
        box = orange_bbox(page)
        if box is None:
            print(f"[{i+1}] nije pronađena narandžasta površina, izreži ručno")
            continue
        crop = page.crop(box)
        # kvadratni okvir sa crnom pozadinom (kao fundus), pa resize
        side = max(crop.size)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(crop, ((side - crop.size[0]) // 2, (side - crop.size[1]) // 2))
        canvas = canvas.resize((args.size, args.size), Image.LANCZOS)
        canvas.save(os.path.join(args.out, f"oct_{i+1:02d}.png"))
        print(f"[{i+1}] OK -> oct_{i+1:02d}.png (box={box})")


if __name__ == "__main__":
    main()
