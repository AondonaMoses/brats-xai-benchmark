import argparse
import csv
from pathlib import Path

import numpy as np


def load_metrics(csv_path):
    with open(csv_path) as f:
        return list(csv.DictReader(f))


def aggregate(rows, method, channel, metric):
    key    = f"{method}_{metric}_{channel}"
    values = []
    for r in rows:
        if key in r and r[key] not in ("nan", "", None):
            try:
                values.append(float(r[key]))
            except ValueError:
                pass
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", required=True)
    p.add_argument("--out_csv",     required=True)
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    models      = ["unet", "att_unet", "transunet", "swin_unetr"]
    conditions  = ["zero_shot", "adapted"]
    channels    = ["wt", "tc", "et"]
    methods     = ["gradcam", "gradcampp"]

    summary_rows = []

    for model in models:
        for condition in conditions:
            csv_path = results_dir / model / condition / "metrics.csv"
            if not csv_path.exists():
                print(f"[MISSING] {csv_path}")
                continue

            rows = load_metrics(csv_path)
            print(f"{model}/{condition}: {len(rows)} subjects")

            for method in methods:
                for channel in channels:
                    ov_mean, ov_std = aggregate(rows, method, channel, "overlap")
                    fa_mean, fa_std = aggregate(rows, method, channel, "faith")
                    summary_rows.append({
                        "model":        model,
                        "condition":    condition,
                        "method":       method,
                        "channel":      channel,
                        "overlap_mean": f"{ov_mean:.4f}",
                        "overlap_std":  f"{ov_std:.4f}",
                        "faith_mean":   f"{fa_mean:.4f}",
                        "faith_std":    f"{fa_std:.4f}",
                    })

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "condition", "method", "channel",
                  "overlap_mean", "overlap_std", "faith_mean", "faith_std"]
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSummary saved: {args.out_csv} ({len(summary_rows)} rows)")


if __name__ == "__main__":
    main()
