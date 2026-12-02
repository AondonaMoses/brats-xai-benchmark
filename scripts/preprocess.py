"""Preprocess BraTS-GLI 2021 and BraTS-Africa (SSA) volumes to 128^3 arrays.

GLI: shuffle all subjects, hold out val (10%) and test (20%), then subsample
     the training set to match the SSA cohort size.
SSA: all Glioma and Other Neoplasm subjects, split into 5 CV folds.

Each subject is saved as <out_dir>/<subject_id>/image.npy (4, 128, 128, 128)
and seg.npy (128, 128, 128).
"""

import argparse
import json
import sys
import random
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import parse_args


GLI_MODALITIES = ["t1", "t1ce", "t2", "flair"]
SSA_MODALITIES = ["t1n", "t1c", "t2w", "t2f"]
TARGET = (128, 128, 128)
GLI_VAL_FRAC = 0.10
GLI_TST_FRAC = 0.20


def resample_vol(vol, target, order=1):
    factors = [t / s for t, s in zip(target, vol.shape)]
    return zoom(vol, factors, order=order)


def zscore(vol, p_lo=0.5, p_hi=99.5):
    mask = vol > 0
    if mask.sum() == 0:
        return vol.astype(np.float32)
    lo, hi = np.percentile(vol[mask], [p_lo, p_hi])
    vol    = np.clip(vol, lo, hi)
    mu, sd = vol[mask].mean(), vol[mask].std()
    return ((vol - mu) / (sd + 1e-8)).astype(np.float32)


def save_subject(out_path, image, seg):
    out_path.mkdir(parents=True, exist_ok=True)
    np.save(str(out_path / "image.npy"), image.astype(np.float32))
    np.save(str(out_path / "seg.npy"),   seg.astype(np.uint8))


def already_done(out_path):
    return (out_path / "image.npy").exists() and (out_path / "seg.npy").exists()


def find_file(subj_dir, key):
    sid = subj_dir.name
    for c in (subj_dir / f"{sid}_{key}.nii.gz",
              subj_dir / f"{sid}-{key}.nii.gz",
              subj_dir / f"{key}.nii.gz"):
        if c.exists():
            return c
    matches = list(subj_dir.glob(f"*{key}*.nii.gz"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Cannot find '{key}' in {subj_dir}")


def load_stack(paths):
    images = []
    for fpath in paths:
        vol = nib.load(str(fpath)).get_fdata().astype(np.float32)
        images.append(zscore(resample_vol(vol, TARGET, order=1)))
    return np.stack(images, axis=0)


def load_seg(path):
    seg = nib.load(str(path)).get_fdata().astype(np.float32)
    return resample_vol(seg, TARGET, order=0).astype(np.uint8)


def process_gli_subject(subj_dir, out_dir):
    out_path = out_dir / subj_dir.name
    if already_done(out_path):
        return
    image = load_stack([find_file(subj_dir, m) for m in GLI_MODALITIES])
    seg   = load_seg(find_file(subj_dir, "seg"))
    save_subject(out_path, image, seg)


def process_ssa_subject(subj_dir, out_dir):
    sid      = subj_dir.name
    out_path = out_dir / sid
    if already_done(out_path):
        return
    paths = [subj_dir / f"{sid}-{m}.nii.gz" for m in SSA_MODALITIES]
    seg_path = subj_dir / f"{sid}-seg.nii.gz"
    for p in paths + [seg_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")
    save_subject(out_path, load_stack(paths), load_seg(seg_path))


def make_gli_splits(all_subjects, n_train, seed):
    subjects = sorted(all_subjects)
    random.Random(seed).shuffle(subjects)

    n_total = len(subjects)
    n_val   = round(n_total * GLI_VAL_FRAC)
    n_test  = round(n_total * GLI_TST_FRAC)

    val  = sorted(subjects[:n_val])
    test = sorted(subjects[n_val:n_val + n_test])
    pool = subjects[n_val + n_test:]

    if len(pool) < n_train:
        raise ValueError(f"Only {len(pool)} GLI subjects left for training, "
                         f"but n_train_gli={n_train}")

    return {"train": sorted(pool[:n_train]), "val": val, "test": test}


def make_ssa_folds(subjects, n_folds, seed):
    subjects = sorted(subjects)
    random.Random(seed).shuffle(subjects)
    n = len(subjects)
    folds = {}
    for i in range(n_folds):
        val_start = i * (n // n_folds)
        val_end   = val_start + (n // n_folds) if i < n_folds - 1 else n
        val   = subjects[val_start:val_end]
        train = [s for s in subjects if s not in val]
        folds[f"fold_{i}"] = {"train": train, "val": val}
    return folds


def run_gli(raw_dir, out_dir, n_train, seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    subj_dirs = {d.name: d for d in sorted(raw_dir.iterdir()) if d.is_dir()}
    print(f"GLI: found {len(subj_dirs)} subjects")

    splits = make_gli_splits(list(subj_dirs), n_train, seed)
    needed = sorted(set(splits["train"]) | set(splits["val"]) | set(splits["test"]))
    print(f"Train: {len(splits['train'])}  Val: {len(splits['val'])}  "
          f"Test: {len(splits['test'])}")

    with open(out_dir / "splits_gli.json", "w") as f:
        json.dump(splits, f, indent=2)

    failed = []
    for i, sid in enumerate(needed, 1):
        print(f"  [{i}/{len(needed)}] {sid}")
        try:
            process_gli_subject(subj_dirs[sid], out_dir)
        except Exception as e:
            print(f"    ERROR: {e}")
            failed.append(sid)

    print(f"GLI done. Failed: {len(failed)} {failed if failed else ''}")


def run_ssa(raw_dirs, out_dir, n_folds, seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    subj_dirs = []
    for d in raw_dirs:
        found = sorted(p for p in d.iterdir() if p.is_dir())
        print(f"SSA: {len(found)} subjects in {d.name}")
        subj_dirs.extend(found)

    processed, failed = [], []
    for i, subj_dir in enumerate(subj_dirs, 1):
        print(f"  [{i}/{len(subj_dirs)}] {subj_dir.name}")
        try:
            process_ssa_subject(subj_dir, out_dir)
            processed.append(subj_dir.name)
        except Exception as e:
            print(f"    ERROR: {e}")
            failed.append(subj_dir.name)

    print(f"SSA done. Processed: {len(processed)}  Failed: {len(failed)}")

    folds = make_ssa_folds(processed, n_folds, seed)
    with open(out_dir / "splits_ssa.json", "w") as f:
        json.dump(folds, f, indent=2)
    for fold, s in folds.items():
        print(f"  {fold}: {len(s['train'])} train, {len(s['val'])} val")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gli_raw",     type=Path, required=True)
    p.add_argument("--ssa_raw",     type=Path, nargs="+", required=True,
                   help="One or more BraTS-Africa folders (e.g. Glioma and Other Neoplasms)")
    p.add_argument("--gli_out",     type=Path, required=True)
    p.add_argument("--ssa_out",     type=Path, required=True)
    p.add_argument("--n_train_gli", type=int, default=146)
    p.add_argument("--n_folds",     type=int, default=5)
    p.add_argument("--seed",        type=int, default=42)
    args = parse_args(p, "preprocess")

    random.seed(args.seed)
    np.random.seed(args.seed)

    run_gli(args.gli_raw, args.gli_out, args.n_train_gli, args.seed)
    run_ssa(args.ssa_raw, args.ssa_out, args.n_folds, args.seed)


if __name__ == "__main__":
    main()
