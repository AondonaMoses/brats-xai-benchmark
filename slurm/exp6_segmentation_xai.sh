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

python scripts/run_segmentation_xai.py \
    --config    configs/xai.yaml \
    --ssa_dir   "$SSA_DIR" \
    --ckpt_root "$CKPT_DIR" \
    --out_dir   "$RESULTS_DIR/exp6"

for MODEL in unet att_unet transunet swin_unetr; do
    python scripts/visualise_segmentation_xai.py \
        --results_dir "$RESULTS_DIR/exp6" \
        --data_dir    "$SSA_DIR" \
        --model       "$MODEL" \
        --condition   both \
        --n_subjects  5
done

echo "End: $(date)"
