import os
import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from src.eval.metrics import compute_metrics


def run_epoch(model, loader, criterion, optimizer, scaler, device, is_train: bool):
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []
    use_amp = device.type == "cuda"

    for images, labels in tqdm(loader, leave=False, desc="Train" if is_train else "Eval"):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * images.size(0)
        probs = torch.softmax(logits.detach(), dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)

        all_probs.append(probs)
        all_preds.append(preds)
        all_targets.append(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_probs = np.concatenate(all_probs)
    return avg_loss, y_true, y_pred, y_probs


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    cfg: dict,
    class_weights: list,
    checkpoint_path: str,
):
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    if cfg.get("use_weighted_loss", True):
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    epochs = int(cfg["epochs"])
    sched_type = cfg.get("scheduler", "cosine")
    if sched_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_qwk = -1.0
    best_epoch = 0
    patience = int(cfg.get("early_stopping_patience", 6))
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, tr_true, tr_pred, tr_probs = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, is_train=True
        )
        val_loss, v_true, v_pred, v_probs = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, is_train=False
        )

        val_metrics = compute_metrics(v_true, v_pred, v_probs)
        val_qwk = val_metrics["qwk"]
        val_f1 = val_metrics["macro_f1"]

        if sched_type == "plateau":
            scheduler.step(val_qwk)
        else:
            scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_qwk": val_qwk,
                "val_macro_f1": val_f1,
            }
        )

        print(
            f"Epoha {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val QWK: {val_qwk:.4f} | "
            f"Val Macro F1: {val_f1:.4f}"
        )

        if val_qwk > best_val_qwk:
            best_val_qwk = val_qwk
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> Sačuvan novi najbolji checkpoint (Val QWK={best_val_qwk:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping na epohi {epoch} (nema napretka {patience} epoha).")
                break

    return history, best_val_qwk, best_epoch