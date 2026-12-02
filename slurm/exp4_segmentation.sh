#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=84G
#SBATCH --time=24:00:00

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
echo "Model: $MODEL"

python scripts/train_segmentation.py \
    --config         configs/segmentation.yaml \
    --model          "$MODEL" \
    --processed_dir  "$GLI_DIR" \
    --checkpoint_dir "$CKPT_DIR/exp4"

echo "End: $(date)"
