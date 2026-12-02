import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import parse_args
from src.data.slice_dataset import SliceDataset
from src.models.builders import get_classifier
from src.xai.methods import GradCAM2D, classifier_target_layer, rise
from src.xai.metrics import faithfulness_classification, overlap, pointing_game

_CMAP = LinearSegmentedColormap.from_list(
    "sal", [(0, (0, 0, 0, 0)), (0.3, (1, 1, 0, 0.4)),
            (0.7, (1, 0.4, 0, 0.7)), (1, (1, 0, 0, 0.95))]
)
LABELS = {0: "NCR", 1: "ED"}


def save_figure(subj_id, view, t1ce, mask, sals, model_name,
                pred_label, true_label, out_path):
    n_cols = 2 + len(sals)
    fig, axes = plt.subplots(1, n_cols, figsize=(n_cols * 3, 3.2), dpi=110)
    fig.suptitle(
        f"{model_name} | {subj_id} | {view}\n"
        f"True: {LABELS.get(true_label, '?')} | Pred: {LABELS.get(pred_label, '?')}",
        fontsize=9, fontweight="bold",
    )

    gt_rgba = np.zeros((*mask.shape, 4), dtype=np.float32)
    gt_rgba[mask > 0] = [1, 0.2, 0.2, 0.6]
    panels = [("T1ce", None), ("GT Mask", gt_rgba)]
    panels += [(name, _CMAP(sal)) for name, sal in sals.items()]

    for ax, (title, overlay) in zip(axes, panels):
        ax.imshow(t1ce, cmap="gray", interpolation="nearest")
        if overlay is not None:
            ax.imshow(overlay, interpolation="nearest")
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ssa_manifest", required=True)
    p.add_argument("--ckpt_dir",     required=True,
                   help="Directory with <model>/<model>_best.pt from train_classifier.py")
    p.add_argument("--out_dir",      required=True)
    p.add_argument("--model",        required=True,
                   choices=["resnet18", "efficientnet", "vit"])
    p.add_argument("--views",        nargs="+", default=["axial", "coronal", "sagittal"])
    p.add_argument("--rise_masks",   type=int, default=500)
    p.add_argument("--n_subjects",   type=int, default=None)
    args = parse_args(p, "classification")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir) / args.model
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = Path(args.ckpt_dir) / args.model / f"{args.model}_best.pt"
    print(f"Loading {ckpt_path}")
    model = get_classifier(args.model, in_ch=4, num_classes=2).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state_dict"])
    model.eval()

    target_layer = classifier_target_layer(model, args.model)
    gcam   = GradCAM2D(model, target_layer, mode="gradcam")
    gcampp = GradCAM2D(model, target_layer, mode="gradcampp")

    ssa_ds = SliceDataset(args.ssa_manifest, views=args.views, augment=False, binary=True)
    n = args.n_subjects or len(ssa_ds)
    print(f"Running XAI on {n} SSA slices...")

    rows = []
    for idx in range(n):
        sample      = ssa_ds[idx]
        inputs      = sample["image"].unsqueeze(0).to(device)
        tumour_mask = (sample["label_map"].numpy() > 0).astype(np.float32)
        true_cls    = int(sample["class_id"])

        with torch.no_grad():
            pred_cls = int(model(inputs).argmax(1)[0].cpu())

        sals = {
            "gradcam":   gcam(inputs, pred_cls),
            "gradcampp": gcampp(inputs, pred_cls),
            "rise":      rise(model, inputs, pred_cls,
                              n_masks=args.rise_masks, device=device),
        }

        row = {
            "subject":    sample["subject"],
            "view":       sample["view"],
            "true_label": true_cls,
            "pred_label": pred_cls,
            "correct":    int(true_cls == pred_cls),
        }
        for key, sal in sals.items():
            row[f"{key}_overlap"]  = overlap(sal, tumour_mask)
            row[f"{key}_faith"]    = faithfulness_classification(
                model, inputs, sal, pred_cls, device=device)
            row[f"{key}_pointing"] = pointing_game(sal, tumour_mask)
        rows.append(row)

        save_figure(sample["subject"], sample["view"], sample["image"][1].numpy(),
                    tumour_mask,
                    {"Grad-CAM": sals["gradcam"], "Grad-CAM++": sals["gradcampp"],
                     "RISE": sals["rise"]},
                    args.model, pred_cls, true_cls,
                    fig_dir / f"{sample['subject']}_{sample['view']}.png")
        print(f"  [{idx + 1}/{n}] {sample['subject']} {sample['view']} "
              f"true={true_cls} pred={pred_cls}")

    gcam.remove_hooks()
    gcampp.remove_hooks()

    metrics_path = out_dir / "xai_metrics.csv"
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nMetrics: {metrics_path}")

    print(f"\nXAI summary: {args.model}")
    for key in sals:
        ov = np.array([r[f"{key}_overlap"] for r in rows], dtype=float)
        fa = np.array([r[f"{key}_faith"] for r in rows], dtype=float)
        pg = np.array([r[f"{key}_pointing"] for r in rows], dtype=float)
        print(f"  {key:10s} | Overlap: {np.nanmean(ov):.3f}+/-{np.nanstd(ov):.3f} | "
              f"Faith: {np.nanmean(fa):.3f}+/-{np.nanstd(fa):.3f} | "
              f"Pointing: {np.nanmean(pg):.3f}")


if __name__ == "__main__":
    main()
