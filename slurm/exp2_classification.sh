#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=84G
#SBATCH --time=06:00:00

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

: "${MODEL:?MODEL must be resnet18, efficientnet or vit}"
echo "Model: $MODEL"

python scripts/train_classifier.py \
    --config       configs/classification.yaml \
    --gli_manifest "$SLICE_DIR/gli/slice_manifest_train.csv" \
    --ssa_manifest "$SLICE_DIR/ssa/slice_manifest.csv" \
    --out_dir      "$RESULTS_DIR/exp2" \
    --model        "$MODEL"

echo "End: $(date)"
