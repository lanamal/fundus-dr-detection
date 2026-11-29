import os
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


CLASS_LABELS = [
    "0 - No DR",
    "1 - Mild",
    "2 - Moderate",
    "3 - Severe",
    "4 - Proliferative DR",
]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray) -> dict:
    qwk = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4],
        target_names=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])

    # Binarna evaluacija za "Referable DR" (klase 2, 3, 4 vs. 0, 1)
    y_true_ref = (y_true >= 2).astype(int)
    y_pred_ref = (y_pred >= 2).astype(int)
    prob_ref = y_probs[:, 2] + y_probs[:, 3] + y_probs[:, 4]

    tn, fp, fn, tp = confusion_matrix(y_true_ref, y_pred_ref, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    try:
        ref_auc = float(roc_auc_score(y_true_ref, prob_ref))
    except ValueError:
        ref_auc = None

    # Prattova provjera: koliko puta je svaka klasa predviđena
    pred_counts = {str(c): int(np.sum(y_pred == c)) for c in range(5)}
    missing_classes = [int(c) for c, cnt in pred_counts.items() if cnt == 0]

    return {
        "qwk": round(qwk, 4),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "per_class": {
            CLASS_LABELS[i]: {
                "precision": round(float(report[CLASS_LABELS[i]]["precision"]), 4),
                "recall": round(float(report[CLASS_LABELS[i]]["recall"]), 4),
                "f1": round(float(report[CLASS_LABELS[i]]["f1-score"]), 4),
                "support": int(report[CLASS_LABELS[i]]["support"]),
            }
            for i in range(5)
        },
        "confusion_matrix": cm.tolist(),
        "referable_dr": {
            "sensitivity": round(sensitivity, 4),
            "specificity": round(specificity, 4),
            "roc_auc": round(ref_auc, 4) if ref_auc is not None else None,
            "tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
        },
        "pratt_check": {
            "predicted_counts_per_class": pred_counts,
            "never_predicted_classes": missing_classes,
            "collapsed_to_single_class": len([c for c in pred_counts.values() if c > 0]) <= 1,
        },
    }


def save_confusion_matrix_plot(cm: list, save_path: str, title: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.figure(figsize=(7, 6))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[0, 1, 2, 3, 4],
        yticklabels=[0, 1, 2, 3, 4],
    )
    plt.title(title)
    plt.xlabel("Predviđena klasa")
    plt.ylabel("Stvarna klasa")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def save_training_curves_plot(history: list, save_path: str, title: str) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_qwk = [h["val_qwk"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_loss, label="Train Loss")
    axes[0].plot(epochs, val_loss, label="Val Loss")
    axes[0].set_title("Loss po epohama")
    axes[0].set_xlabel("Epoha")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, val_qwk, color="green", label="Val QWK")
    axes[1].set_title("Validacijski QWK po epohama")
    axes[1].set_xlabel("Epoha")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()