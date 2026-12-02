import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from src.eval.metrics import compute_metrics, DiceBCELoss


class SegTrainer:

    def __init__(self, model, train_loader, val_loader,
                 checkpoint_dir: str, model_name: str,
                 lr: float = 1e-4, max_epochs: int = 300,
                 patience: int = 30, device: str = "cuda"):

        self.model          = model.to(device)
        self.train_loader   = train_loader
        self.val_loader     = val_loader
        self.checkpoint_dir = Path(checkpoint_dir)
        self.model_name     = model_name
        self.max_epochs     = max_epochs
        self.patience       = patience
        self.device         = device

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.criterion  = DiceBCELoss()
        self.optimizer  = torch.optim.AdamW(model.parameters(), lr=lr,
                                            weight_decay=1e-5)
        self.scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max_epochs, eta_min=1e-6)
        self.scaler     = torch.amp.GradScaler("cuda")
        self.writer     = SummaryWriter(
            log_dir=str(self.checkpoint_dir.parent.parent /
                        "logs" / model_name))

        self.best_dsc   = 0.0
        self.no_improve = 0
        self.history    = []

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0

        for images, labels in self.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = self.model(images)
                loss  = self.criterion(preds, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def _val_epoch(self) -> dict:
        self.model.eval()
        all_preds, all_labels = [], []

        for images, labels in self.val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = torch.sigmoid(self.model(images))
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())

        preds  = torch.cat(all_preds,  dim=0)
        labels = torch.cat(all_labels, dim=0)
        return compute_metrics(preds, labels)

    def _save_checkpoint(self, epoch: int, metrics: dict, best: bool = False):
        state = {
            "epoch":       epoch,
            "model_state": self.model.state_dict(),
            "optim_state": self.optimizer.state_dict(),
            "metrics":     metrics,
        }
        torch.save(state, str(self.checkpoint_dir / f"{self.model_name}_last.pt"))
        if best:
            torch.save(state, str(self.checkpoint_dir / f"{self.model_name}_best.pt"))

    def _log(self, epoch: int, train_loss: float, metrics: dict):
        self.writer.add_scalar("loss/train", train_loss, epoch)
        for k, v in metrics.items():
            if not np.isnan(v):
                self.writer.add_scalar(f"val/{k}", v, epoch)

        row = {"epoch": epoch, "train_loss": round(train_loss, 6)}
        row.update({k: round(v, 4) for k, v in metrics.items()})
        self.history.append(row)

        def fmt(v):
            return f"{v:.4f}" if not np.isnan(v) else "nan"

        print(f"  epoch {epoch:03d} | loss {train_loss:.4f} | "
              f"dsc_mean {fmt(metrics['dsc_mean'])} | "
              f"dsc_WT {fmt(metrics['dsc_WT'])} | "
              f"dsc_TC {fmt(metrics['dsc_TC'])} | "
              f"dsc_ET {fmt(metrics['dsc_ET'])}")

    def train(self):
        print(f"Training {self.model_name} on {self.device}")
        t0 = time.time()

        for epoch in range(1, self.max_epochs + 1):
            train_loss = self._train_epoch(epoch)
            metrics    = self._val_epoch()
            self.scheduler.step()
            self._log(epoch, train_loss, metrics)

            improved = metrics["dsc_mean"] > self.best_dsc
            if improved:
                self.best_dsc   = metrics["dsc_mean"]
                self.no_improve = 0
            else:
                self.no_improve += 1

            self._save_checkpoint(epoch, metrics, best=improved)

            if self.no_improve >= self.patience:
                print(f"Early stopping at epoch {epoch}")
                break

        elapsed = (time.time() - t0) / 3600
        print(f"Done. Best val dsc_mean: {self.best_dsc:.4f} | "
              f"Time: {elapsed:.2f}h")

        with open(str(self.checkpoint_dir / f"{self.model_name}_history.json"), "w") as f:
            json.dump(self.history, f, indent=2)

        self.writer.close()
        return self.best_dsc
