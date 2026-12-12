"""
Training and Evaluation Engine for Stage 1 Tumor Triage Classifier.
Computes Accuracy, Precision, Recall, F1-Score, and handles model checkpointing.
"""

from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_one_epoch_triage(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Train for one epoch, returning (loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device).unsqueeze(1)  # (B, 1)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(logits) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_acc = correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_triage(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Evaluate the triage classifier on validation/testing set.
    Computes Loss, Accuracy, Precision, Recall, and F1-score.
    """
    model.eval()
    running_loss = 0.0
    tp, fp, tn, fn = 0, 0, 0, 0
    total = 0

    all_preds = []
    all_targets = []
    all_probs = []

    for batch in dataloader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device).unsqueeze(1)

        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).float()

        p_flat = preds.view(-1).cpu()
        l_flat = labels.view(-1).cpu()

        tp += int(((p_flat == 1.0) & (l_flat == 1.0)).sum().item())
        fp += int(((p_flat == 1.0) & (l_flat == 0.0)).sum().item())
        tn += int(((p_flat == 0.0) & (l_flat == 0.0)).sum().item())
        fn += int(((p_flat == 0.0) & (l_flat == 1.0)).sum().item())
        total += labels.size(0)

        all_preds.extend(p_flat.tolist())
        all_targets.extend(l_flat.tolist())
        all_probs.extend(probs.view(-1).cpu().tolist())

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_loss = running_loss / total if total > 0 else 0.0

    return {
        "loss": mean_loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1_score,
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "all_preds": all_preds,
        "all_targets": all_targets,
        "all_probs": all_probs,
    }


def train_triage_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 5,
    lr: float = 1e-4,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Full training routine for Stage 1 Triage Classifier.
    Saves best checkpoint based on validation F1-score.
    """
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_precision": [],
        "val_recall": [],
        "val_f1": [],
    }

    best_f1 = -1.0
    best_metrics = {}

    print(f"Starting Triage Model Training on device: {device} | Epochs: {epochs}")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch_triage(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_metrics = evaluate_triage(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_precision"].append(val_metrics["precision"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_f1"].append(val_metrics["f1"])

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] ({elapsed:.1f}s) "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc*100:.1f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']*100:.1f}% "
            f"Prec: {val_metrics['precision']:.3f} Rec: {val_metrics['recall']:.3f} F1: {val_metrics['f1']:.3f}"
        )

        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_metrics = val_metrics
            if checkpoint_path:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "metrics": val_metrics,
                }, checkpoint_path)
                print(f"  -> Saved new best model checkpoint (F1: {best_f1:.4f}) to {checkpoint_path}")

    return {
        "history": history,
        "best_metrics": best_metrics,
    }
