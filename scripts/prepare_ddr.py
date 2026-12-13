import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import cv2
import pandas as pd

from src.data.dataset import build_path_map
from src.data.preprocessing import crop_black_borders


def process_one(args):
    src_path, dst_path, size = args
    if os.path.exists(dst_path):
        return True
    img_bgr = cv2.imread(src_path)
    if img_bgr is None:
        return False
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    cropped = crop_black_borders(img_rgb)
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    out_bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
    cv2.imwrite(dst_path, out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--splits_csv", type=str, default="splits/ddr_splits.csv")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.splits_csv)
    path_map = build_path_map(args.raw_dir, "ddr")

    tasks = []
    missing = 0
    for fname in df["filename"]:
        if fname not in path_map:
            missing += 1
            continue
        tasks.append((path_map[fname], os.path.join(args.out_dir, fname), args.size))

    print(f"Pronađeno {len(tasks)} slika za obradu (nedostaje: {missing}).")

    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for ok in ex.map(process_one, tasks):
            done += 1
            if not ok:
                failed += 1
            if done % 1000 == 0 or done == len(tasks):
                print(f"Obrađeno: {done}/{len(tasks)} (grešaka: {failed})")


if __name__ == "__main__":
    main()