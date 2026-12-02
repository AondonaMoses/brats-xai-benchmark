import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import parse_args
from src.data.brats_dataset import BraTSDataset, load_split
from src.models.builders import get_segmenter
from src.xai.methods import GradCAM3D, segmenter_target_layer
from src.xai.metrics import faithfulness_segmentation, overlap

MODELS   = ["unet", "att_unet", "transunet", "swin_unetr"]
CHANNELS = ["wt", "tc", "et"]


def load_model(model_name, ckpt_path, device):
    model = get_segmenter(model_name).to(device)
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def run_xai_for_model(model, model_name, subjects, subject_ids, out_dir, device):
    target_layer = segmenter_target_layer(model, model_name)
    cams = {
        "gradcam":   GradCAM3D(model, target_layer, mode="gradcam"),
        "gradcampp": GradCAM3D(model, target_layer, mode="gradcampp"),
    }
    for method in cams:
        (out_dir / method).mkdir(parents=True, exist_ok=True)

    rows = []
    for i, ((image, label), subj_id) in enumerate(zip(subjects, subject_ids), 1):
        inputs = image[None].to(device)
        label  = label.numpy()
        row    = {"subject": subj_id}

        for ch_idx, ch_name in enumerate(CHANNELS):
            mask = label[ch_idx]
            sals = {method: cam(inputs, ch_idx) for method, cam in cams.items()}
            for method, sal in sals.items():
                np.save(out_dir / method / f"{subj_id}_{ch_name}.npy", sal)
                row[f"{method}_overlap_{ch_name}"] = overlap(sal, mask)
            for method, sal in sals.items():
                row[f"{method}_faith_{ch_name}"] = faithfulness_segmentation(
                    model, inputs, sal, mask, ch_idx, device=device)

        rows.append(row)
        print(f"  [{i}/{len(subjects)}] {subj_id} done")

    for cam in cams.values():
        cam.remove_hooks()
    return rows


def write_metrics(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ssa_dir",    required=True,
                   help="Processed SSA directory containing splits_ssa.json")
    p.add_argument("--ckpt_root",  required=True,
                   help="Directory containing the exp4/ and exp5/ checkpoint folders")
    p.add_argument("--out_dir",    required=True)
    p.add_argument("--fold",       type=int, default=0)
    p.add_argument("--models",     nargs="+", default=MODELS, choices=MODELS)
    p.add_argument("--n_subjects", type=int, default=None)
    args = parse_args(p, "segmentation")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    subject_list = load_split(args.ssa_dir, "ssa", fold=args.fold)["val"]
    dataset      = BraTSDataset(args.ssa_dir, subject_list, augment=False)
    n            = args.n_subjects or len(dataset)
    subjects     = [dataset[i] for i in range(n)]
    subject_ids  = subject_list[:n]
    print(f"SSA fold {args.fold}: evaluating {n} validation subjects")

    ckpt_root = Path(args.ckpt_root)
    for model_name in args.models:
        print(f"\n{'=' * 60}\nModel: {model_name}")
        conditions = {
            "zero_shot": ckpt_root / "exp4" / f"{model_name}_gli_best.pt",
            "adapted":   ckpt_root / "exp5" / f"{model_name}_ssa_full_ft_fold{args.fold}_best.pt",
        }
        for condition, ckpt_path in conditions.items():
            if not ckpt_path.exists():
                print(f"  [SKIP] {condition}: {ckpt_path} not found")
                continue

            print(f"  {condition}: {ckpt_path}")
            model   = load_model(model_name, ckpt_path, device)
            out_dir = Path(args.out_dir) / model_name / condition
            out_dir.mkdir(parents=True, exist_ok=True)

            t0   = time.time()
            rows = run_xai_for_model(model, model_name, subjects, subject_ids, out_dir, device)
            write_metrics(rows, out_dir / "metrics.csv")
            print(f"  Metrics: {out_dir / 'metrics.csv'} | {(time.time() - t0) / 60:.1f} min")

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
