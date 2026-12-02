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

FT_STRATEGIES = ["head_only", "partial_ft", "full_ft"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_head_params(model: torch.nn.Module, model_name: str):
    if model_name == "swin_unetr":
        return model.out.parameters()
    return model.head.parameters()


def apply_ft_strategy(model: torch.nn.Module, strategy: str, model_name: str):
    if strategy == "full_ft":
        for p in model.parameters():
            p.requires_grad = True
        return

    if strategy == "head_only":
        for p in model.parameters():
            p.requires_grad = False
        for p in get_head_params(model, model_name):
            p.requires_grad = True
        return

    if strategy == "partial_ft":
        for p in model.parameters():
            p.requires_grad = False

        if model_name == "swin_unetr":
            for name, p in model.named_parameters():
                if any(k in name for k in ["decoder", "out"]):
                    p.requires_grad = True
        else:
            for name, p in model.named_parameters():
                if any(k in name for k in ["dec", "bot", "head"]):
                    p.requires_grad = True


def count_trainable(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_pretrained(model: torch.nn.Module, ckpt_path: str,
                    device: str) -> torch.nn.Module:
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",          type=str, required=True,
                        choices=["unet", "att_unet", "transunet", "swin_unetr"])
    parser.add_argument("--strategy",       type=str, required=True,
                        choices=FT_STRATEGIES)
    parser.add_argument("--fold",           type=int, required=True)
    parser.add_argument("--ssa_dir",        type=str, required=True)
    parser.add_argument("--pretrained_ckpt",type=str, required=True,
                        help="Path to best GLI checkpoint for this model")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--epochs",         type=int, default=100)
    parser.add_argument("--lr",             type=float, default=1e-5)
    parser.add_argument("--patience",       type=int, default=15)
    parser.add_argument("--num_workers",    type=int, default=4)
    parser.add_argument("--seed",           type=int, default=42)
    args = parse_args(parser, "adapt")

    set_seed(args.seed + args.fold)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    split = load_split(args.ssa_dir, "ssa", fold=args.fold)
    batch_size = BATCH_SIZES[args.model]

    train_ds = BraTSDataset(args.ssa_dir, split["train"], augment=True)
    val_ds   = BraTSDataset(args.ssa_dir, split["val"],   augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=True)

    print(f"SSA train: {len(train_ds)} | val: {len(val_ds)} | batch: {batch_size}")

    model = get_segmenter(args.model, in_ch=4, out_ch=3)
    model = load_pretrained(model, args.pretrained_ckpt, device)
    print(f"Loaded pretrained weights: {args.pretrained_ckpt}")

    apply_ft_strategy(model, args.strategy, args.model)
    n_trainable = count_trainable(model)
    n_total     = sum(p.numel() for p in model.parameters())
    print(f"Strategy: {args.strategy} | Trainable: {n_trainable:,} / {n_total:,} "
          f"({100 * n_trainable / n_total:.1f}%)")

    run_name = f"{args.model}_ssa_{args.strategy}_fold{args.fold}"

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

    result = {
        "model":        args.model,
        "strategy":     args.strategy,
        "fold":         args.fold,
        "best_dsc_mean": best_dsc,
        "n_trainable":  n_trainable,
        "n_total":      n_total,
    }
    out_path = Path(args.checkpoint_dir) / f"{run_name}_result.json"
    with open(str(out_path), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
