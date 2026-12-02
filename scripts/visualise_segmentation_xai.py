import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap


_CMAP_SAL = LinearSegmentedColormap.from_list(
    "saliency",
    [(0, (0, 0, 0, 0)),
     (0.3, (1, 1, 0, 0.4)),
     (0.7, (1, 0.4, 0, 0.7)),
     (1.0, (1, 0, 0, 0.95))],
)

_GT_COLORS = {
    1: (0.2, 0.6, 1.0, 0.55),
    2: (0.2, 0.9, 0.2, 0.45),
    4: (1.0, 0.2, 0.2, 0.65),
}


def _tumour_slice_idx(label_3d, axis, offset=3):
    n   = label_3d.shape[axis]
    mid = n // 2
    best_idx, best_area = mid, -1
    for i in range(max(0, mid - offset), min(n - 1, mid + offset) + 1):
        area = int((np.take(label_3d, i, axis=axis) > 0).sum())
        if area > best_area:
            best_area, best_idx = area, i
    return best_idx


def _make_gt_overlay(label_2d):
    H, W   = label_2d.shape
    overlay = np.zeros((H, W, 4), dtype=np.float32)
    for lv, color in _GT_COLORS.items():
        mask = label_2d == lv
        for c in range(4):
            overlay[mask, c] = color[c]
    return overlay


def _make_sal_overlay(saliency_2d):
    rgba = _CMAP_SAL(saliency_2d)
    return rgba.astype(np.float32)


def plot_subject(subj_id, t1ce_3d, label_3d, sal_gc_3d, sal_gcpp_3d,
                 out_path, model_name, condition):
    n_rows      = 4
    n_cols      = 3
    view_labels = ["Axial", "Coronal", "Sagittal"]

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * 3.5, n_rows * 3.2),
        dpi=120,
    )
    fig.suptitle(
        f"{model_name.upper()} | {condition.replace('_',' ').title()} | {subj_id}",
        fontsize=13, fontweight="bold", y=1.01,
    )

    row_titles = ["T1ce MRI", "GT Mask", "Grad-CAM", "Grad-CAM++"]

    def _show(ax, mri, overlay, row, col):
        ax.imshow(mri, cmap="gray", interpolation="nearest")
        ax.imshow(overlay, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if col == 0:
            ax.set_ylabel(row_titles[row], fontsize=9, fontweight="bold",
                          rotation=90, labelpad=4)
        if row == 0:
            ax.set_title(view_labels[col], fontsize=9)

    for col, axis in enumerate([0, 1, 2]):
        best_idx = _tumour_slice_idx(label_3d, axis)
        mri_sl   = np.take(t1ce_3d,  best_idx, axis=axis)
        lbl_sl   = np.take(label_3d, best_idx, axis=axis)

        gc_sl   = np.take(sal_gc_3d,   best_idx, axis=axis)
        gcpp_sl = np.take(sal_gcpp_3d, best_idx, axis=axis)

        _show(axes[0, col], mri_sl,
              np.zeros((*mri_sl.shape, 4), dtype=np.float32), 0, col)
        _show(axes[1, col], mri_sl, _make_gt_overlay(lbl_sl), 1, col)
        _show(axes[2, col], mri_sl, _make_sal_overlay(gc_sl), 2, col)
        _show(axes[3, col], mri_sl, _make_sal_overlay(gcpp_sl), 3, col)

    legend_patches = [
        mpatches.Patch(color=_GT_COLORS[1][:3], label="NCR"),
        mpatches.Patch(color=_GT_COLORS[2][:3], label="ED"),
        mpatches.Patch(color=_GT_COLORS[4][:3], label="ET"),
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=3, fontsize=8, framealpha=0.7,
               bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=120)
    plt.close(fig)


def visualise_condition(results_dir, model_name, condition,
                        data_dir, n_subjects=None):
    cond_dir  = results_dir / model_name / condition
    fig_dir   = cond_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    gc_dir = cond_dir / "gradcam"
    if not gc_dir.exists():
        print(f"  [SKIP] no gradcam dir at {gc_dir}")
        return

    wt_files  = sorted(gc_dir.glob("*_wt.npy"))
    subj_ids  = [f.stem.replace("_wt", "") for f in wt_files]
    if n_subjects:
        subj_ids = subj_ids[:n_subjects]

    print(f"  Generating figures for {len(subj_ids)} subjects...")

    for subj_id in subj_ids:
        subj_data_dir = data_dir / subj_id
        img_path = subj_data_dir / "image.npy"
        lbl_path = subj_data_dir / "seg.npy"

        if not img_path.exists():
            print(f"    [SKIP] {subj_id}: raw data not found")
            continue

        volume_4ch = np.load(img_path)
        label_3d   = np.load(lbl_path)
        t1ce_3d    = volume_4ch[1]

        def _load(method, ch):
            p = cond_dir / method / f"{subj_id}_{ch}.npy"
            return np.load(p) if p.exists() else None

        sal_gc_3d   = _load("gradcam",   "wt")
        sal_gcpp_3d = _load("gradcampp", "wt")

        if sal_gc_3d is None or sal_gcpp_3d is None:
            print(f"    [SKIP] {subj_id}: saliency files missing")
            continue

        out_path = fig_dir / f"{subj_id}.png"
        plot_subject(
            subj_id, t1ce_3d, label_3d, sal_gc_3d, sal_gcpp_3d,
            out_path, model_name, condition,
        )

    print(f"  Figures saved: {fig_dir}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", required=True)
    p.add_argument("--data_dir",    required=True,
                   help="Processed SSA data dir with subject subdirs")
    p.add_argument("--model",       required=True,
                   choices=["unet", "att_unet", "transunet", "swin_unetr"])
    p.add_argument("--condition",   required=True,
                   choices=["zero_shot", "adapted", "both"])
    p.add_argument("--n_subjects",  type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    results_dir = Path(args.results_dir)
    data_dir    = Path(args.data_dir)

    conditions = ["zero_shot", "adapted"] if args.condition == "both" \
                 else [args.condition]

    for condition in conditions:
        print(f"\n{args.model} / {condition}")
        visualise_condition(
            results_dir, args.model, condition,
            data_dir, args.n_subjects,
        )


if __name__ == "__main__":
    main()
