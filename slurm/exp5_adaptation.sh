#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=84G
#SBATCH --time=08:00:00

module load gcc
module load python
module load cuda
module load arrow
module load gcc opencv/4.12

set -e

cd "${SLURM_SUBMIT_DIR:-.}"
source slurm/env.sh
source "$VENV/bin/activate"
echo "Virtual environment: $VIRTUAL_ENV"
echo "Job ID: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | Start: $(date)"

: "${MODEL:?MODEL must be unet, att_unet, transunet or swin_unetr}"
: "${STRATEGY:?STRATEGY must be head_only, partial_ft or full_ft}"
echo "Model: $MODEL | Strategy: $STRATEGY"

for FOLD in 0 1 2 3 4; do
    echo "--- fold $FOLD ---"
    python scripts/adapt_segmentation.py \
        --config          configs/segmentation.yaml \
        --model           "$MODEL" \
        --strategy        "$STRATEGY" \
        --fold            "$FOLD" \
        --ssa_dir         "$SSA_DIR" \
        --pretrained_ckpt "$CKPT_DIR/exp4/${MODEL}_gli_best.pt" \
        --checkpoint_dir  "$CKPT_DIR/exp5"
done

echo "End: $(date)"
