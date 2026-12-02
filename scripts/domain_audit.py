import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def estimate_snr(volume: np.ndarray) -> float:
    signal     = volume[volume > 0]
    background = volume[volume == 0]
    if len(signal) == 0 or len(background) == 0:
        return float("nan")
    return float(signal.mean() / (background.std() + 1e-8))


def estimate_cnr(volume: np.ndarray, seg) -> float:
    if seg is None:
        return float("nan")
    tumour_mask = seg > 0
    normal_mask = (volume > 0) & (seg == 0)
    if tumour_mask.sum() == 0 or normal_mask.sum() == 0:
        return float("nan")
    t = volume[tumour_mask]
    n = volume[normal_mask]
    return float(abs(t.mean() - n.mean()) / (n.std() + 1e-8))


def tumour_volumes(seg) -> dict:
    if seg is None:
        return {"WT": None, "TC": None, "ET": None}
    return {
        "WT": int((seg > 0).sum()),
        "TC": int(np.isin(seg, [1, 4]).sum()),
        "ET": int((seg == 4).sum()),
    }


def audit_subject(subj_dir: Path, dataset: str) -> dict:
    img_path = subj_dir / "image.npy"
    seg_path = subj_dir / "seg.npy"

    if not img_path.exists():
        return {}

    vol = np.load(str(img_path))
    seg = np.load(str(seg_path)) if seg_path.exists() else None

    ref   = vol[1] if vol.shape[0] > 1 else vol[0]
    brain = ref[ref > 0]

    row = {
        "subject":    subj_dir.name,
        "dataset":    dataset,
        "n_channels": vol.shape[0],
    }

    if len(brain) > 0:
        row.update({
            "mean": float(brain.mean()),
            "std":  float(brain.std()),
            "p5":   float(np.percentile(brain, 5)),
            "p95":  float(np.percentile(brain, 95)),
            "snr":  estimate_snr(ref),
            "cnr":  estimate_cnr(ref, seg),
        })
    else:
        row.update({"mean": None, "std": None, "p5": None,
                    "p95": None, "snr": None, "cnr": None})

    tv = tumour_volumes(seg)
    row.update({"vol_WT": tv["WT"], "vol_TC": tv["TC"], "vol_ET": tv["ET"]})
    return row


def print_summary(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("DOMAIN AUDIT SUMMARY")
    print("=" * 60)
    for dataset, grp in df.groupby("dataset"):
        print(f"\n  {dataset.upper()}  (n={len(grp)})")
        for col in ["mean", "std", "snr", "cnr", "vol_WT"]:
            vals = grp[col].dropna()
            if len(vals) == 0:
                continue
            print(f"    {col:8s}: mean={vals.mean():.3f}  std={vals.std():.3f}"
                  f"  min={vals.min():.3f}  max={vals.max():.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gli_dir", type=str, required=True)
    parser.add_argument("--ssa_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for dataset, d in [("gli", args.gli_dir), ("ssa", args.ssa_dir)]:
        base = Path(d)
        if not base.exists():
            print(f"[warn] {dataset.upper()} processed dir not found: {base}")
            continue
        subjects = [s for s in sorted(base.iterdir())
                    if s.is_dir() and (s / "image.npy").exists()]
        print(f"Auditing {dataset.upper()}: {len(subjects)} subjects")
        for subj in tqdm(subjects, desc=dataset.upper()):
            row = audit_subject(subj, dataset)
            if row:
                rows.append(row)

    if not rows:
        print("No subjects found - domain audit skipped.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(str(out_dir / "domain_audit.csv"), index=False)
    print(f"Audit CSV saved: {out_dir / 'domain_audit.csv'}")

    print_summary(df)

    summary = {}
    for dataset, grp in df.groupby("dataset"):
        summary[dataset] = {}
        for col in ["mean", "std", "snr", "cnr", "vol_WT", "vol_TC", "vol_ET"]:
            vals = grp[col].dropna()
            if len(vals) == 0:
                continue
            summary[dataset][col] = {
                "mean": round(float(vals.mean()), 4),
                "std":  round(float(vals.std()),  4),
                "min":  round(float(vals.min()),  4),
                "max":  round(float(vals.max()),  4),
            }

    with open(str(out_dir / "domain_audit_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved: {out_dir / 'domain_audit_summary.json'}")


if __name__ == "__main__":
    main()
