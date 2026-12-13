import argparse
import subprocess
import sys

GROUPS = {
    "models": [
        "configs/effnet_b0_ddr_224.yaml",
        "configs/resnet50_ddr_224.yaml",
        "configs/swin_tiny_ddr_224.yaml",
    ],
    "resolution": [
        "configs/effnet_b0_ddr_384.yaml",
        "configs/effnet_b0_ddr_512.yaml",
    ],
    "preprocessing": [
        "configs/effnet_b0_ddr_224_ben_graham.yaml",
        "configs/effnet_b0_ddr_224_clahe.yaml",
    ],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument(
        "--group",
        type=str,
        default="all",
        choices=["all", "models", "resolution", "preprocessing"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--results_dir", type=str, default="results")
    args = parser.parse_args()

    if args.group == "all":
        configs = GROUPS["models"] + GROUPS["resolution"] + GROUPS["preprocessing"]
    else:
        configs = GROUPS[args.group]

    total = len(configs) * len(args.seeds)
    idx = 0
    for cfg in configs:
        for seed in args.seeds:
            idx += 1
            print(f"\n{'='*60}")
            print(f"[{idx}/{total}] {cfg} | seed={seed}")
            print(f"{'='*60}")
            cmd = [
                sys.executable,
                "run_experiment.py",
                "--config", cfg,
                "--data_dir", args.data_dir,
                "--checkpoint_dir", args.checkpoint_dir,
                "--results_dir", args.results_dir,
                "--seed", str(seed),
                "--skip_if_exists",
            ]
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()