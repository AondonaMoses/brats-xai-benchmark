#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00

module load gcc
module load python

set -e

cd "${SLURM_SUBMIT_DIR:-.}"
source slurm/env.sh
source "$VENV/bin/activate"
echo "Virtual environment: $VIRTUAL_ENV"
echo "Job ID: $SLURM_JOB_ID | Node: $SLURMD_NODENAME | Start: $(date)"

python scripts/preprocess.py \
    --config      configs/data.yaml \
    --gli_raw     "$GLI_RAW" \
    --ssa_raw     "$SSA_GLIOMA_RAW" "$SSA_OTHER_RAW" \
    --gli_out     "$GLI_DIR" \
    --ssa_out     "$SSA_DIR"

python scripts/domain_audit.py \
    --gli_dir "$GLI_DIR" \
    --ssa_dir "$SSA_DIR" \
    --out_dir "$RESULTS_DIR/exp1_audit"

echo "End: $(date)"
