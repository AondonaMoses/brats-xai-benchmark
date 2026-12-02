#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00

module load gcc
module load python

set -e

cd "${SLURM_SUBMIT_DIR:-.}"
source slurm/env.sh
source "$VENV/bin/activate"
echo "Virtual environment: $VIRTUAL_ENV"
echo "Job ID: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | Start: $(date)"

python scripts/aggregate_adaptation.py \
    --ckpt_dir "$CKPT_DIR/exp5" \
    --out_dir  "$RESULTS_DIR/exp5"

python scripts/aggregate_segmentation_xai.py \
    --results_dir "$RESULTS_DIR/exp6" \
    --out_csv     "$RESULTS_DIR/exp6/summary.csv"

echo "End: $(date)"
