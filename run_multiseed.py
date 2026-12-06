import argparse
import glob
import json
import os
import subprocess
import sys
import pandas as pd


def export_all_runs_to_csv(results_dir: str, out_csv: str) -> None:
    json_files = sorted(glob.glob(os.path.join(results_dir, "*_kaggle_seed*_metrics.json")))
    rows = []

    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            data = json.load(f)

        cfg = data["config"]
        tm = data["test_metrics"]
        pc = tm["per_class"]
        ref = tm["referable_dr"]

        rows.append({
            "experiment": cfg["experiment_name"],
            "model_name": cfg["model_name"],
            "seed": cfg["seed"],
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

    if rows:
        df = pd.DataFrame(rows).sort_values(["model_name", "seed"]).reset_index(drop=True)
        df.to_csv(out_csv, index=False)
        print(f"\nSačuvan CSV svih pokretanja ({len(df)} redova) -> {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456, 789, 1024])
    args = parser.parse_args()

    for s in args.seeds:
        print(f"\n{'='*60}")
        print(f"Pokrećem: {args.config} | seed={s}")
        print(f"{'='*60}")
        cmd = [
            sys.executable,
            "run_experiment.py",
            "--config", args.config,
            "--data_dir", args.data_dir,
            "--checkpoint_dir", args.checkpoint_dir,
            "--results_dir", args.results_dir,
            "--seed", str(s),
            "--skip_if_exists",
        ]
        subprocess.run(cmd, check=True)

    export_all_runs_to_csv(
        args.results_dir,
        os.path.join(args.results_dir, "week5_all_runs.csv"),
    )


if __name__ == "__main__":
    main()
