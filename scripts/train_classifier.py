import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, balanced_accuracy_score)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.config import parse_args
from src.data.slice_dataset import SliceDataset
from src.models.builders import get_classifier


def compute_class_weights(dataset, num_classes=2, device="cuda"):
    counts = torch.zeros(num_classes)
    for sample in dataset:
        counts[sample["class_id"]] += 1
    weights = counts.sum() / (num_classes * counts.clamp(min=1))
    return weights.to(device)


def train_one_epoch(model, loader, criterion, optimiser, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        imgs  = batch["image"].to(device)
        lbls  = batch["class_id"].to(device)
        optimiser.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, lbls)
        loss.backward()
        optimiser.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (logits.argmax(1) == lbls).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_probs, all_labels = [], [], []
    for batch in loader:
        imgs  = batch["image"].to(device)
        lbls  = batch["class_id"].to(device)
        logits = model(imgs)
        loss   = criterion(logits, lbls)
        probs  = torch.softmax(logits, dim=1)
        preds  = logits.argmax(1)
        total_loss += loss.item() * imgs.size(0)
        correct    += (preds == lbls).sum().item()
        total      += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())
        all_labels.extend(lbls.cpu().numpy())
    avg_loss = total_loss / total
    acc      = correct / total
    bal_acc  = balanced_accuracy_score(all_labels, all_preds)
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except Exception:
        auc = float("nan")
    return avg_loss, acc, bal_acc, auc, all_preds, all_probs, all_labels


def print_report(labels, preds, split_name):
    print(f"\n  {split_name} Classification Report:")
    print(classification_report(labels, preds, labels=[0, 1],
                                target_names=["NCR", "ED"],
                                zero_division=0))
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    print(f"  Confusion Matrix:\n{cm}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gli_manifest", required=True)
    p.add_argument("--ssa_manifest", required=True)
    p.add_argument("--out_dir",      required=True)
    p.add_argument("--model",        required=True,
                   choices=["resnet18", "efficientnet", "vit"])
    p.add_argument("--views",        nargs="+",
                   default=["axial", "coronal", "sagittal"])
    p.add_argument("--epochs",       type=int,   default=50)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--lr",           type=float, default=1e-4)
    p.add_argument("--val_split",    type=float, default=0.2,
                   help="Fraction of GLI data for validation")
    p.add_argument("--seed",         type=int,   default=42)
    args = parse_args(p, "train")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    out_dir = Path(args.out_dir) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nLoading GLI slices ({args.views})...")
    gli_full = SliceDataset(
        args.gli_manifest,
        views=args.views,
        augment=False,
        oversample_ncr=True,
        binary=True,
    )

    n_val   = int(len(gli_full) * args.val_split)
    n_train = len(gli_full) - n_val
    train_ds, val_ds = random_split(
        gli_full, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed)
    )

    train_ds.dataset.augment = True

    print("\nLoading SSA slices (zero-shot test)...")
    ssa_ds = SliceDataset(
        args.ssa_manifest,
        views=args.views,
        augment=False,
        oversample_ncr=False,
        binary=True,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)
    ssa_loader   = DataLoader(ssa_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)

    print(f"\nBuilding {args.model}...")
    model = get_classifier(args.model, in_ch=4, num_classes=2).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {n_params:,}")

    weights   = compute_class_weights(gli_full, num_classes=2, device=device)
    print(f"  Class weights: NCR={weights[0]:.3f}, ED={weights[1]:.3f}")
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs, eta_min=1e-6
    )

    best_val_auc   = 0.0
    saved          = False
    best_ckpt_path = out_dir / f"{args.model}_best.pt"
    log_rows       = []

    print(f"\nTraining for {args.epochs} epochs...\n")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimiser, device)
        val_loss, val_acc, val_bal_acc, val_auc, \
            val_preds, val_probs, val_labels = evaluate(
            model, val_loader, criterion, device)

        scheduler.step()
        elapsed = time.time() - t0

        print(f"  epoch {epoch:03d} | "
              f"train_loss {train_loss:.4f} | train_acc {train_acc:.4f} | "
              f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | "
              f"val_bal_acc {val_bal_acc:.4f} | val_auc {val_auc:.4f} | "
              f"{elapsed:.1f}s")

        log_rows.append({
            "epoch": epoch,
            "train_loss": f"{train_loss:.4f}",
            "train_acc":  f"{train_acc:.4f}",
            "val_loss":   f"{val_loss:.4f}",
            "val_acc":    f"{val_acc:.4f}",
            "val_bal_acc":f"{val_bal_acc:.4f}",
            "val_auc":    f"{val_auc:.4f}",
        })

        if not saved or val_auc > best_val_auc:
            best_val_auc = val_auc
            saved        = True
            torch.save({
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "val_auc":          val_auc,
                "val_bal_acc":      val_bal_acc,
            }, best_ckpt_path)

    log_path = out_dir / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"\nTraining log: {log_path}")

    print(f"\nLoading best checkpoint (val AUC={best_val_auc:.4f})...")
    ckpt  = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    _, _, val_bal_acc, val_auc, val_preds, _, val_labels = evaluate(
        model, val_loader, criterion, device)
    print_report(val_labels, val_preds, "GLI Val")

    _, _, ssa_bal_acc, ssa_auc, ssa_preds, ssa_probs, ssa_labels = evaluate(
        model, ssa_loader, criterion, device)
    print_report(ssa_labels, ssa_preds, "SSA Zero-Shot")

    ssa_pred_rows = []
    ssa_loader2 = DataLoader(ssa_ds, batch_size=1, shuffle=False)
    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(ssa_loader2):
            imgs   = batch["image"].to(device)
            logits = model(imgs)
            probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
            ssa_pred_rows.append({
                "subject":    batch["subject"][0],
                "view":       batch["view"][0],
                "true_label": int(batch["class_id"][0]),
                "pred_label": int(logits.argmax(1)[0].cpu()),
                "prob_ncr":   f"{probs[0]:.4f}",
                "prob_ed":    f"{probs[1]:.4f}",
            })

    pred_path = out_dir / "ssa_predictions.csv"
    with open(pred_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ssa_pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ssa_pred_rows)

    summary = {
        "model":         args.model,
        "views":         "+".join(args.views),
        "gli_val_auc":   f"{val_auc:.4f}",
        "gli_val_bacc":  f"{val_bal_acc:.4f}",
        "ssa_test_auc":  f"{ssa_auc:.4f}",
        "ssa_test_bacc": f"{ssa_bal_acc:.4f}",
    }
    summary_path = out_dir / "summary.csv"
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(f"\nSSA predictions: {pred_path}")
    print(f"Summary: {summary_path}")
    print("\nFinal results:")
    print(f"  GLI Val  AUC: {val_auc:.4f} | Bal-Acc: {val_bal_acc:.4f}")
    print(f"  SSA Test AUC: {ssa_auc:.4f} | Bal-Acc: {ssa_bal_acc:.4f}")


if __name__ == "__main__":
    main()
