"""
Training script.

Usage (from the deeplearning/ folder):
    python train.py --task multiclass --model cnn1d
    python train.py --task binary     --model eegnet
    python train.py --task multiclass --model cnn1d --epochs 50 --lr 0.0005
"""

import argparse
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

import config
from data.dataset import EEGDataset
from models.cnn1d  import CNN1D
from models.eegnet import EEGNet


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(model_name: str, num_classes: int) -> nn.Module:
    if model_name == "cnn1d":
        return CNN1D(num_classes=num_classes, dropout=config.CNN1D_DROPOUT)
    elif model_name == "eegnet":
        return EEGNet(
            num_classes=num_classes,
            num_channels=config.NUM_CHANNELS,
            num_timepoints=config.NUM_TIMEPOINTS,
            F1=config.EEGNET_F1,
            D=config.EEGNET_D,
            F2=config.EEGNET_F2,
            dropout=config.EEGNET_DROPOUT,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def split_dataset(dataset, val_split, test_split, seed):
    n       = len(dataset)
    n_test  = int(n * test_split)
    n_val   = int(n * val_split)
    n_train = n - n_val - n_test
    gen     = torch.Generator().manual_seed(seed)
    return random_split(dataset, [n_train, n_val, n_test], generator=gen)


# ── One epoch ─────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss = correct = total = 0

    with torch.set_grad_enabled(train):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss   = criterion(logits, y)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(y)
            correct    += (logits.argmax(1) == y).sum().item()
            total      += len(y)

    return total_loss / total, correct / total


# ── Main training function ────────────────────────────────────────────────────

def train(
    task:       str = "multiclass",
    model_name: str = "cnn1d",
    num_epochs: int = config.NUM_EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr:         float = config.LEARNING_RATE,
    save:       bool  = True,
):
    device = get_device()
    print(f"\n{'='*60}")
    print(f"  Task      : {task}")
    print(f"  Model     : {model_name}")
    print(f"  Device    : {device}")
    print(f"  Epochs    : {num_epochs}")
    print(f"{'='*60}\n")

    # ── Data ──────────────────────────────────────────────────────────────
    dataset   = EEGDataset(config.DATA_ROOT, task=task)
    train_ds, val_ds, test_ds = split_dataset(
        dataset, config.VAL_SPLIT, config.TEST_SPLIT, config.RANDOM_SEED
    )
    print(f"Dataset split  →  train: {len(train_ds)}  |  "
          f"val: {len(val_ds)}  |  test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(model_name, dataset.num_classes()).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters     →  {num_params:,}\n")

    # ── Training setup ────────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                  weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs
    )

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   [],
    }
    best_val_acc  = 0.0
    best_model_state = None

    # ── Epoch loop ────────────────────────────────────────────────────────
    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:3d}/{num_epochs}  "
            f"| train  loss={train_loss:.4f}  acc={train_acc:.4f}  "
            f"| val  loss={val_loss:.4f}  acc={val_acc:.4f}  "
            f"| {elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc     = val_acc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

    # ── Test evaluation ───────────────────────────────────────────────────
    model.load_state_dict(best_model_state)
    test_loss, test_acc = run_epoch(
        model, test_loader, criterion, None, device, train=False
    )
    print(f"\nTest accuracy: {test_acc:.4f}  (best val acc: {best_val_acc:.4f})")

    # ── Save checkpoint ───────────────────────────────────────────────────
    if save:
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        ckpt_path = os.path.join(
            config.CHECKPOINT_DIR, f"{model_name}_{task}.pt"
        )
        torch.save({
            "model_state": best_model_state,
            "history":     history,
            "test_acc":    test_acc,
            "config": {
                "task": task, "model": model_name,
                "num_classes": dataset.num_classes(),
            },
        }, ckpt_path)
        print(f"Checkpoint saved → {ckpt_path}")

    return model, history, test_acc


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",   choices=["multiclass", "binary"],
                        default="multiclass")
    parser.add_argument("--model",  choices=["cnn1d", "eegnet"],
                        default="cnn1d")
    parser.add_argument("--epochs", type=int,   default=config.NUM_EPOCHS)
    parser.add_argument("--lr",     type=float, default=config.LEARNING_RATE)
    parser.add_argument("--batch",  type=int,   default=config.BATCH_SIZE)
    args = parser.parse_args()

    train(
        task=args.task,
        model_name=args.model,
        num_epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch,
    )
