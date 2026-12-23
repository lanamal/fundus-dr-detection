import argparse
import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, roc_auc_score


def bootstrap_test_metrics(preds_files: list, n_boot: int = 1000, seed: int = 42) -> dict:
    if not preds_files:
        return {}

    rng = np.random.default_rng(seed)
    stats = {"qwk": [], "macro_f1": [], "accuracy": [], "ref_sens": [], "ref_spec": [], "ref_auc": []}

    for pf in preds_files:
        df_p = pd.read_csv(pf)
        y_true = df_p["y_true"].values
        y_pred = df_p["y_pred"].values
        probs = df_p[["p0", "p1", "p2", "p3", "p4"]].values
        n = len(y_true)

        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yt = y_true[idx]
            yp = y_pred[idx]
            pr = probs[idx]

            stats["qwk"].append(cohen_kappa_score(yt, yp, weights="quadratic"))
            stats["macro_f1"].append(f1_score(yt, yp, average="macro", zero_division=0))
            stats["accuracy"].append(accuracy_score(yt, yp))

            yt_ref = (yt >= 2).astype(int)
            yp_ref = (yp >= 2).astype(int)
            p_ref = pr[:, 2] + pr[:, 3] + pr[:, 4]

            tn, fp, fn, tp = confusion_matrix(yt_ref, yp_ref, labels=[0, 1]).ravel()
            stats["ref_sens"].append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
            stats["ref_spec"].append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
            try:
                stats["ref_auc"].append(roc_auc_score(yt_ref, p_ref))
            except ValueError:
                pass

    ci = {}
    for k, vals in stats.items():
        if vals:
            low, high = np.percentile(vals, [2.5, 97.5])
            ci[k] = f"[{low:.4f}, {high:.4f}]"
        else:
            ci[k] = "-"
    return ci


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--n_boot", type=int, default=1000)
    args = parser.parse_args()

    runs_csv = os.path.join(args.results_dir, "week5_all_runs.csv")
    df = pd.read_csv(runs_csv)

    metrics_cols = [
        ("qwk", "QWK", "qwk"),
        ("macro_f1", "Macro F1", "macro_f1"),
        ("accuracy", "Accuracy", "accuracy"),
        ("ref_sensitivity", "Ref_Sensitivity", "ref_sens"),
        ("ref_specificity", "Ref_Specificity", "ref_spec"),
        ("ref_roc_auc", "Ref_ROC_AUC", "ref_auc"),
        ("f1_0_no_dr", "F1_0_NoDR", None),
        ("f1_1_mild", "F1_1_Mild", None),
        ("f1_2_moderate", "F1_2_Moderate", None),
        ("f1_3_severe", "F1_3_Severe", None),
        ("f1_4_proliferative", "F1_4_Prolif", None),
    ]

    model_prefix_map = {
        "efficientnet_b0": "effnet_b0_kaggle_seed*_preds.csv",
        "resnet50": "resnet50_kaggle_seed*_preds.csv",
        "swin_tiny_patch4_window7_224": "swin_tiny_kaggle_seed*_preds.csv",
    }

    summary_rows = []
    plot_data = []

    for model_name, grp in df.groupby("model_name"):
        row = {"Model": model_name, "N_seeds": len(grp)}
        preds_pattern = model_prefix_map.get(model_name, "")
        preds_files = sorted(glob.glob(os.path.join(args.results_dir, preds_pattern))) if preds_pattern else []

        if len(preds_files) != len(grp):
            print(f"[UPOZORENJE] {model_name}: N_seeds={len(grp)}, ali pronađeno {len(preds_files)} _preds.csv fajlova!")
        else:
            print(f"[OK] {model_name}: svih {len(preds_files)} _preds.csv fajlova pronađeno.")

        ci = bootstrap_test_metrics(preds_files, n_boot=args.n_boot)

        for col, label, ci_key in metrics_cols:
            mean_val = grp[col].mean()
            std_val = grp[col].std(ddof=1) if len(grp) > 1 else 0.0
            row[f"{label} (mean ± std)"] = f"{mean_val:.4f} ± {std_val:.4f}"
            if ci_key and ci_key in ci:
                row[f"{label} (95% CI)"] = ci[ci_key]

        summary_rows.append(row)
        plot_data.append({
            "Model": model_name,
            "qwk_mean": grp["qwk"].mean(),
            "qwk_std": grp["qwk"].std(ddof=1) if len(grp) > 1 else 0.0,
            "f1_mean": grp["macro_f1"].mean(),
            "f1_std": grp["macro_f1"].std(ddof=1) if len(grp) > 1 else 0.0,
        })

    summary_df = pd.DataFrame(summary_rows)
    out_csv = os.path.join(args.results_dir, "week5_summary.csv")
    summary_df.to_csv(out_csv, index=False)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print("\n=== NOVA TABELA POREĐENJA MODELA (5. SEDMICA) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSačuvano u: {out_csv}")

    pdf = pd.DataFrame(plot_data)
    x = np.arange(len(pdf))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, pdf["qwk_mean"], width, yerr=pdf["qwk_std"], capsize=5, label="QWK")
    ax.bar(x + width / 2, pdf["f1_mean"], width, yerr=pdf["f1_std"], capsize=5, label="Macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels(pdf["Model"], rotation=10)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Rezultat (mean ± std)")
    ax.set_title("Poređenje baseline modela (Kaggle APTOS)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.results_dir, "week5_comparison.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
