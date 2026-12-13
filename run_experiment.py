import argparse
import os
import pandas as pd
import torch
import torch.nn as nn

from src.data.dataset import build_path_map, create_dataloaders, load_class_weights
from src.eval.metrics import (
    compute_metrics,
    save_confusion_matrix_plot,
    save_training_curves_plot,
)
from src.models.factory import build_model
from src.train.trainer import run_epoch, train_model
from src.utils import load_config, save_json, seed_everything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip_if_exists", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.seed is not None:
        cfg["seed"] = args.seed
        if not cfg["experiment_name"].endswith(f"_seed{args.seed}"):
            cfg["experiment_name"] = f"{cfg['experiment_name']}_seed{args.seed}"

    exp_name = cfg["experiment_name"]
    metrics_path = os.path.join(args.results_dir, f"{exp_name}_metrics.json")

    if args.skip_if_exists and os.path.exists(metrics_path):
        print(f"[SKIP] Već postoji: {metrics_path}")
        return

    seed_everything(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Uređaj: {device} | Eksperiment: {exp_name} | Seed: {cfg['seed']}")

    splits_df = pd.read_csv(cfg["splits_csv"])
    path_map = build_path_map(args.data_dir, cfg["dataset"])
    class_weights = load_class_weights(cfg["class_weights_csv"], cfg["dataset"])

    train_loader, val_loader, test_loader = create_dataloaders(
        splits_df=splits_df,
        id_col=cfg["id_col"],
        path_map=path_map,
        img_size=int(cfg["img_size"]),
        batch_size=int(cfg["batch_size"]),
        num_workers=int(cfg.get("num_workers", 2)),
        use_weighted_sampler=bool(cfg.get("use_weighted_sampler", False)),
        class_weights=class_weights,
        preprocessing=str(cfg.get("preprocessing", "none")),
        crop_borders=bool(cfg.get("crop_borders", False)),
    )

    model = build_model(
        model_name=cfg["model_name"],
        num_classes=int(cfg["num_classes"]),
        pretrained=bool(cfg.get("pretrained", True)),
        drop_rate=float(cfg.get("drop_rate", 0.2)),
    ).to(device)

    ckpt_path = os.path.join(args.checkpoint_dir, f"{exp_name}_best.pth")
    history, best_val_qwk, best_epoch = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        cfg=cfg,
        class_weights=class_weights,
        checkpoint_path=ckpt_path,
    )

    print("\nUčitavam najbolji checkpoint za test evaluaciju...")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    test_loss, y_true, y_pred, y_probs = run_epoch(
        model, test_loader, criterion, None, scaler, device, is_train=False
    )
    test_metrics = compute_metrics(y_true, y_pred, y_probs)

    results_payload = {
        "config": cfg,
        "best_epoch": best_epoch,
        "best_val_qwk": best_val_qwk,
        "test_loss": round(test_loss, 4),
        "test_metrics": test_metrics,
        "history": history,
    }

    cm_path = os.path.join(args.results_dir, f"{exp_name}_cm.png")
    curves_path = os.path.join(args.results_dir, f"{exp_name}_curves.png")
    preds_path = os.path.join(args.results_dir, f"{exp_name}_preds.csv")

    save_json(results_payload, metrics_path)
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        cm_path,
        title=f"Matrica konfuzije - {exp_name} (Test)",
    )
    save_training_curves_plot(
        history, curves_path, title=f"Trening krive - {exp_name}"
    )

    preds_df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "p0": y_probs[:, 0],
        "p1": y_probs[:, 1],
        "p2": y_probs[:, 2],
        "p3": y_probs[:, 3],
        "p4": y_probs[:, 4],
    })
    preds_df.to_csv(preds_path, index=False)

    print("\n=== TEST REZULTATI ===")
    print(f"QWK:           {test_metrics['qwk']}")
    print(f"Macro F1:      {test_metrics['macro_f1']}")
    print(f"Accuracy:      {test_metrics['accuracy']}")
    print(f"Referable DR:  {test_metrics['referable_dr']}")
    print(f"Pratt check:   {test_metrics['pratt_check']}")


if __name__ == "__main__":
    main()
