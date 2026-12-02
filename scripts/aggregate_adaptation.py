import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODELS     = ["unet", "att_unet", "transunet", "swin_unetr"]
STRATEGIES = ["head_only", "partial_ft", "full_ft"]
FOLDS      = [0, 1, 2, 3, 4]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=str, required=True,
                        help="exp5 checkpoint directory containing *_result.json files")
    parser.add_argument("--out_dir",  type=str, required=True)
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    out_dir  = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    missing = []

    for model in MODELS:
        for strategy in STRATEGIES:
            fold_scores = []
            for fold in FOLDS:
                run_name  = f"{model}_ssa_{strategy}_fold{fold}"
                json_path = ckpt_dir / f"{run_name}_result.json"
                if not json_path.exists():
                    missing.append(str(json_path))
                    continue
                with open(json_path) as f:
                    result = json.load(f)
                fold_scores.append(result["best_dsc_mean"])
                rows.append({
                    "model":       model,
                    "strategy":    strategy,
                    "fold":        fold,
                    "dsc_mean":    result["best_dsc_mean"],
                    "n_trainable": result.get("n_trainable"),
                    "n_total":     result.get("n_total"),
                })

            if fold_scores:
                arr = np.array(fold_scores)
                print(f"  {model:12s} | {strategy:10s} | "
                      f"DSC {arr.mean():.4f} +/- {arr.std():.4f} "
                      f"(n={len(arr)})")

    if missing:
        print(f"\n  Missing {len(missing)} result files:")
        for m in missing:
            print(f"    {m}")

    df = pd.DataFrame(rows)
    df.to_csv(str(out_dir / "exp5_fold_results.csv"), index=False)

    summary = []
    for model in MODELS:
        for strategy in STRATEGIES:
            sub = df[(df["model"] == model) & (df["strategy"] == strategy)]
            if sub.empty:
                continue
            scores = sub["dsc_mean"].values
            summary.append({
                "model":    model,
                "strategy": strategy,
                "dsc_mean": round(float(scores.mean()), 4),
                "dsc_std":  round(float(scores.std()),  4),
                "n_folds":  len(scores),
            })

    summary_df = pd.DataFrame(summary)
    summary_df = summary_df.sort_values("dsc_mean", ascending=False)
    summary_df.to_csv(str(out_dir / "exp5_summary.csv"), index=False)

    print("\nSummary table:")
    print(summary_df.to_string(index=False))

    with open(str(out_dir / "exp5_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
