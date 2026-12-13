import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_ddr_runs(results_dir: str) -> pd.DataFrame:
    pattern = os.path.join(results_dir, "*_ddr_*_seed*_metrics.json")
    json_files = sorted(glob.glob(pattern))
    rows = []

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)

        cfg = data["config"]
        tm = data["test_metrics"]
        pc = tm["per_class"]
        ref = tm["referable_dr"]
        exp_name = cfg["experiment_name"]
        base_exp = exp_name.rsplit("_seed", 1)[0]

        rows.append({
            "base_experiment": base_exp,
            "experiment": exp_name,
            "model_name": cfg["model_name"],
            "img_size": int(cfg["img_size"]),
            "preprocessing": cfg.get("preprocessing", "none"),
            "seed": int(cfg["seed"]),
            "best_epoch": data["best_epoch"],
            "best_val_qwk": data["best_val_qwk"],
            "test_loss": data["test_loss"],
            "qwk": tm["qwk"],
            "macro_f1": tm["macro_f1"],
            "accuracy": tm["accuracy"],
            "ref_sensitivity": ref["sensitivity"],
            "ref_specificity": ref["specificity"],
            "ref_roc_auc": ref["roc_auc"],
            "f1_0_no_dr": pc["0 - No DR"]["f1"],
            "f1_1_mild": pc["1 - Mild"]["f1"],
            "f1_2_moderate": pc["2 - Moderate"]["f1"],
            "f1_3_severe": pc["3 - Severe"]["f1"],
            "f1_4_proliferative": pc["4 - Proliferative DR"]["f1"],
            "collapsed": tm["pratt_check"]["collapsed_to_single_class"],
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["base_experiment", "seed"]).reset_index(drop=True)


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["qwk", "macro_f1", "accuracy", "ref_sensitivity", "ref_specificity", "ref_roc_auc"]
    summary_rows = []

    for base_exp, grp in df.groupby("base_experiment", sort=False):
        row = {
            "base_experiment": base_exp,
            "model_name": grp["model_name"].iloc[0],
            "img_size": grp["img_size"].iloc[0],
            "preprocessing": grp["preprocessing"].iloc[0],
            "n_seeds": len(grp),
        }
        for m in metrics:
            mean_val = grp[m].mean()
            std_val = grp[m].std(ddof=1) if len(grp) > 1 else 0.0
            row[f"{m}_mean"] = round(mean_val, 4)
            row[f"{m}_std"] = round(std_val, 4)
            row[f"{m}_fmt"] = f"{mean_val:.4f} ± {std_val:.4f}"
        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def plot_bar_comparison(summary_df: pd.DataFrame, order: list, labels: list, title: str, out_path: str):
    sub = summary_df[summary_df["base_experiment"].isin(order)].copy()
    if len(sub) < 2:
        return
    sub["order_idx"] = sub["base_experiment"].apply(order.index)
    sub = sub.sort_values("order_idx")
    used_labels = [labels[order.index(e)] for e in sub["base_experiment"]]

    x = np.arange(len(sub))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (m, name) in enumerate([("qwk", "QWK"), ("macro_f1", "Macro F1"), ("ref_roc_auc", "Ref. ROC-AUC")]):
        ax.bar(
            x + (i - 1) * width,
            sub[f"{m}_mean"],
            width,
            yerr=sub[f"{m}_std"],
            capsize=4,
            label=name,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(used_labels)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Rezultat (Test)")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Sačuvan grafikon -> {out_path}")


def main():
    results_dir = "results"
    df = load_ddr_runs(results_dir)
    if df.empty:
        print("Nema pronađenih DDR rezultata u results/*_ddr_*_seed*_metrics.json.")
        return

    all_csv = os.path.join(results_dir, "week6_all_runs.csv")
    df.to_csv(all_csv, index=False)
    print(f"Sačuvani svi runovi ({len(df)} redova) -> {all_csv}")

    summary = build_summary(df)
    sum_csv = os.path.join(results_dir, "week6_summary.csv")
    summary.to_csv(sum_csv, index=False)
    print(f"Sačuvan sažetak -> {sum_csv}\n")

    cols = ["base_experiment", "n_seeds", "qwk_fmt", "macro_f1_fmt", "accuracy_fmt", "ref_sensitivity_fmt", "ref_specificity_fmt"]
    print(summary[cols].to_string(index=False))

    plot_bar_comparison(
        summary,
        ["effnet_b0_ddr_224", "resnet50_ddr_224", "swin_tiny_ddr_224"],
        ["EfficientNet-B0", "ResNet50", "Swin-Tiny"],
        "Week 6: Poređenje modela na DDR skupu (224×224)",
        os.path.join(results_dir, "week6_models_ddr.png"),
    )
    plot_bar_comparison(
        summary,
        ["effnet_b0_ddr_224", "effnet_b0_ddr_384", "effnet_b0_ddr_512"],
        ["224×224", "384×384", "512×512"],
        "Week 6: Ablacija rezolucije na DDR (EfficientNet-B0)",
        os.path.join(results_dir, "week6_ablation_resolution.png"),
    )
    plot_bar_comparison(
        summary,
        ["effnet_b0_ddr_224", "effnet_b0_ddr_224_ben_graham", "effnet_b0_ddr_224_clahe"],
        ["Standard (Crop)", "Ben Graham", "CLAHE"],
        "Week 6: Ablacija predobrade na DDR (EfficientNet-B0, 224×224)",
        os.path.join(results_dir, "week6_ablation_preprocessing.png"),
    )


if __name__ == "__main__":
    main()