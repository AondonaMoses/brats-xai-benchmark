#!/bin/bash
# Usage: ACCOUNT=def-yourpi bash slurm/submit.sh <stage>
# Stages: preprocess, slices, exp2, exp3, exp4, exp5, exp6, aggregate

set -e
cd "$(dirname "$0")/.."
source slurm/env.sh

: "${ACCOUNT:?Set ACCOUNT to your allocation, e.g. ACCOUNT=def-yourpi}"
mkdir -p "$LOG_DIR"

SEG_MODELS=(unet att_unet transunet swin_unetr)
CLS_MODELS=(resnet18 efficientnet vit)
STRATEGIES=(head_only partial_ft full_ft)

submit() {
    local name=$1; shift
    sbatch --account="$ACCOUNT" --job-name="$name" \
        --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err" "$@"
}

case "$1" in
    preprocess)
        submit preprocess slurm/preprocess.sh ;;
    slices)
        submit extract_slices slurm/extract_slices.sh ;;
    exp2)
        for m in "${CLS_MODELS[@]}"; do
            submit "exp2_${m}" --export=ALL,MODEL="$m" slurm/exp2_classification.sh
        done ;;
    exp3)
        for m in "${CLS_MODELS[@]}"; do
            submit "exp3_${m}" --export=ALL,MODEL="$m" slurm/exp3_classification_xai.sh
        done ;;
    exp4)
        for m in "${SEG_MODELS[@]}"; do
            submit "exp4_${m}" --export=ALL,MODEL="$m" slurm/exp4_segmentation.sh
        done ;;
    exp5)
        for m in "${SEG_MODELS[@]}"; do
            for s in "${STRATEGIES[@]}"; do
                submit "exp5_${m}_${s}" --export=ALL,MODEL="$m",STRATEGY="$s" \
                    slurm/exp5_adaptation.sh
            done
        done ;;
    exp6)
        submit exp6_xai slurm/exp6_segmentation_xai.sh ;;
    aggregate)
        submit aggregate slurm/aggregate.sh ;;
    *)
        echo "Unknown stage: $1"
        echo "Stages: preprocess, slices, exp2, exp3, exp4, exp5, exp6, aggregate"
        exit 1 ;;
esac
