import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import parse_args
from src.data.brats_dataset import BraTSDataset, load_split
from src.models.builders import get_segmenter
from src.training.trainer import SegTrainer


BATCH_SIZES = {
    "unet":       8,
    "att_unet":   8,
    "transunet":  4,
    "swin_unetr": 2,
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",         type=str, required=True,
                        choices=["unet", "att_unet", "transunet", "swin_unetr"])
    parser.add_argument("--processed_dir", type=str, required=True)
    parser.add_argument("--checkpoint_dir",type=str, required=True)
    parser.add_argument("--dataset",       type=str, default="gli",
                        choices=["gli", "ssa"])
    parser.add_argument("--fold",          type=int, default=0)
    parser.add_argument("--epochs",        type=int, default=300)
    parser.add_argument("--lr",            type=float, default=1e-4)
    parser.add_argument("--patience",      type=int, default=30)
    parser.add_argument("--num_workers",   type=int, default=4)
    parser.add_argument("--seed",          type=int, default=42)
    args = parse_args(parser, "train")

    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    split = load_split(args.processed_dir, args.dataset,
                       fold=args.fold if args.dataset == "ssa" else None)

    batch_size = BATCH_SIZES[args.model]

    train_ds = BraTSDataset(args.processed_dir, split["train"], augment=True)
    val_ds   = BraTSDataset(args.processed_dir, split["val"],   augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | "
          f"Batch: {batch_size}")

    model = get_segmenter(args.model, in_ch=4, out_ch=3)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model} | Params: {n_params:,}")

    run_name = f"{args.model}_{args.dataset}"
    if args.dataset == "ssa":
        run_name += f"_fold{args.fold}"

    trainer = SegTrainer(
        model          = model,
        train_loader   = train_loader,
        val_loader     = val_loader,
        checkpoint_dir = args.checkpoint_dir,
        model_name     = run_name,
        lr             = args.lr,
        max_epochs     = args.epochs,
        patience       = args.patience,
        device         = device,
    )

    best_dsc = trainer.train()
    print(f"Best val dsc_mean: {best_dsc:.4f}")

    result = {"model": args.model, "dataset": args.dataset,
              "best_dsc_mean": best_dsc}
    out_path = Path(args.checkpoint_dir) / f"{run_name}_result.json"
    with open(str(out_path), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
