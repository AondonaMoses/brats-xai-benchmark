"""Extract one representative 2D slice per view from each preprocessed volume.

Axial: slice with the largest tumour area.
Coronal / sagittal: slice with the most tumour pixels within middle +/- offset.

Slice class by priority: ET if any ET pixels, else NCR if NCR >= ED, else ED.
Outputs <out_dir>/<view>/<subject>_<view>.npz and a manifest CSV.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import parse_args


LABEL_BG, LABEL_NCR, LABEL_ED, LABEL_ET = 0, 1, 2, 4

CLASS_NAMES = {LABEL_BG: "bg", LABEL_NCR: "ncr", LABEL_ED: "ed", LABEL_ET: "et"}
CLASS_IDS   = {LABEL_BG: 0,    LABEL_NCR: 1,     LABEL_ED: 2,    LABEL_ET: 3}


def tumour_area(label_slice):
    return int((label_slice > 0).sum())


def best_slice_axial(label_3d):
    areas = np.array([tumour_area(label_3d[i]) for i in range(label_3d.shape[0])])
    if areas.max() == 0:
        return label_3d.shape[0] // 2
    return int(areas.argmax())


def best_slice_offset(label_3d, axis, offset=3):
    n   = label_3d.shape[axis]
    mid = n // 2
    candidates = list(range(max(0, mid - offset), min(n - 1, mid + offset) + 1))
    areas = np.array([tumour_area(np.take(label_3d, i, axis=axis)) for i in candidates])

    if areas.max() == 0:
        full = np.array([tumour_area(np.take(label_3d, i, axis=axis)) for i in range(n)])
        return n // 2 if full.max() == 0 else int(full.argmax())

    return candidates[int(areas.argmax())]


def derive_class(label_slice):
    n_et  = int((label_slice == LABEL_ET).sum())
    n_ncr = int((label_slice == LABEL_NCR).sum())
    n_ed  = int((label_slice == LABEL_ED).sum())
    total = n_et + n_ncr + n_ed

    if n_et > 0:
        key = LABEL_ET
    elif n_ncr >= n_ed:
        key = LABEL_NCR
    elif n_ed > 0:
        key = LABEL_ED
    else:
        return CLASS_IDS[LABEL_BG], CLASS_NAMES[LABEL_BG], 0
    return CLASS_IDS[key], CLASS_NAMES[key], total


def extract_slice(volume_4ch, label_3d, axis, idx):
    image = np.take(volume_4ch, idx, axis=axis + 1)
    label = np.take(label_3d,   idx, axis=axis)
    return image.astype(np.float32), label.astype(np.int16)


def process_subject(subj_dir, out_dir, offset, exclude_bg):
    image_path = subj_dir / "image.npy"
    label_path = subj_dir / "seg.npy"
    if not image_path.exists() or not label_path.exists():
        print(f"  [SKIP] {subj_dir.name}: missing image.npy or seg.npy")
        return []

    volume_4ch = np.load(image_path)
    label_3d   = np.load(label_path)
    subj_id    = subj_dir.name
    rows       = []

    for view_name, axis in (("axial", 0), ("coronal", 1), ("sagittal", 2)):
        if axis == 0:
            idx = best_slice_axial(label_3d)
        else:
            idx = best_slice_offset(label_3d, axis, offset)

        image_2d, label_2d = extract_slice(volume_4ch, label_3d, axis, idx)
        class_id, class_name, tumour_px = derive_class(label_2d)

        if exclude_bg and class_id == CLASS_IDS[LABEL_BG]:
            continue

        view_dir = out_dir / view_name
        view_dir.mkdir(parents=True, exist_ok=True)
        out_path = view_dir / f"{subj_id}_{view_name}.npz"
        np.savez_compressed(
            out_path,
            image=image_2d,
            label_map=label_2d,
            class_id=np.array(class_id, dtype=np.int32),
        )

        rows.append({
            "subject":    subj_id,
            "view":       view_name,
            "slice_idx":  idx,
            "class_id":   class_id,
            "class_name": class_name,
            "tumour_px":  tumour_px,
            "path":       str(out_path),
        })

    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",   required=True, type=Path,
                   help="Processed data directory with one folder per subject")
    p.add_argument("--out_dir",    required=True, type=Path)
    p.add_argument("--split_file", type=Path, default=None,
                   help="splits JSON; required when --split is not 'all'")
    p.add_argument("--split",      default="all",
                   choices=["all", "train", "val", "test"])
    p.add_argument("--offset",     type=int, default=3)
    p.add_argument("--exclude_bg", action="store_true")
    args = parse_args(p, "slices")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    subj_dirs = sorted(d for d in args.data_dir.iterdir() if d.is_dir())

    if args.split != "all":
        if args.split_file is None:
            p.error("--split_file is required when --split is not 'all'")
        with open(args.split_file) as f:
            keep = set(json.load(f)[args.split])
        subj_dirs = [d for d in subj_dirs if d.name in keep]

    print(f"Processing {len(subj_dirs)} subjects from {args.data_dir}")

    all_rows = []
    for i, subj_dir in enumerate(subj_dirs, 1):
        print(f"[{i}/{len(subj_dirs)}] {subj_dir.name}")
        all_rows.extend(process_subject(subj_dir, args.out_dir,
                                        args.offset, args.exclude_bg))

    suffix = "" if args.split == "all" else f"_{args.split}"
    manifest_path = args.out_dir / f"slice_manifest{suffix}.csv"
    if all_rows:
        with open(manifest_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

    print(f"Done. {len(all_rows)} slices extracted. Manifest: {manifest_path}")
    for cls, count in sorted(Counter(r["class_name"] for r in all_rows).items()):
        print(f"  {cls:6s}: {count}")


if __name__ == "__main__":
    main()
