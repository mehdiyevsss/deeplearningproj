"""
Evaluation utilities.

Provides:
  - confusion matrix plot
  - per-class accuracy
  - classification report (precision, recall, F1)
  - training curve plot
  - side-by-side model comparison
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
)

import config


# ── Prediction collection ─────────────────────────────────────────────────────

def collect_predictions(model, loader, device):
    """Run model over a DataLoader and return (all_preds, all_labels)."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            preds = model(X).argmax(1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(y.numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_training_curves(history: dict, title: str = "Training Curves",
                         save_path: str = None):
    """Plot loss and accuracy curves from a history dict."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"],   label="Val")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"],   label="Val")
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names: list,
                           title: str = "Confusion Matrix",
                           save_path: str = None):
    """Plot a normalised confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(max(8, len(class_names)), max(6, len(class_names))))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()


def compare_models(results: dict, save_path: str = None):
    """
    Bar chart comparing multiple models.

    Args:
        results: dict like
            {
                "CNN1D – Multiclass": 0.82,
                "EEGNet – Multiclass": 0.79,
                "CNN1D – Binary": 0.91,
                "EEGNet – Binary": 0.89,
            }
    """
    labels = list(results.keys())
    values = [v * 100 for v in results.values()]   # convert to %

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, values, color=["#4C72B0", "#55A868", "#C44E52", "#8172B2"])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Model Comparison")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()


# ── Full evaluation report ────────────────────────────────────────────────────

def full_report(model, loader, class_names: list, device,
                title: str = "Model", save_dir: str = None):
    """
    Print classification report + plot confusion matrix.
    Returns (accuracy, report_dict).
    """
    y_pred, y_true = collect_predictions(model, loader, device)

    acc = accuracy_score(y_true, y_pred)
    print(f"\n{'─'*50}")
    print(f"  {title}  —  Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"{'─'*50}")
    print(classification_report(y_true, y_pred, target_names=class_names,
                                 zero_division=0))

    cm_path = os.path.join(save_dir, f"{title.replace(' ', '_')}_cm.png") \
              if save_dir else None
    plot_confusion_matrix(y_true, y_pred, class_names,
                          title=f"{title} — Confusion Matrix",
                          save_path=cm_path)
    return acc
