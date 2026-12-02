#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00

module load gcc
module load python

set -e

cd "${SLURM_SUBMIT_DIR:-.}"
source slurm/env.sh
source "$VENV/bin/activate"
echo "Virtual environment: $VIRTUAL_ENV"
echo "Job ID: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | Start: $(date)"

python scripts/extract_slices.py \
    --config     configs/data.yaml \
    --data_dir   "$GLI_DIR" \
    --out_dir    "$SLICE_DIR/gli" \
    --split_file "$GLI_DIR/splits_gli.json" \
    --split      train \
    --exclude_bg

python scripts/extract_slices.py \
    --config     configs/data.yaml \
    --data_dir   "$SSA_DIR" \
    --out_dir    "$SLICE_DIR/ssa" \
    --exclude_bg

echo "End: $(date)"
