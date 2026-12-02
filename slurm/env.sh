#!/bin/bash
# Paths used by every job. Override any of these by exporting them before submitting.

DATA_ROOT="${DATA_ROOT:-$HOME/scratch/xai_data}"
VENV="${VENV:-$HOME/ENV}"

GLI_RAW="${GLI_RAW:-$HOME/scratch/BraTS/BraTS2021_Training}"
SSA_GLIOMA_RAW="${SSA_GLIOMA_RAW:-$HOME/scratch/BraTS/BraTS-Africa/95_Glioma}"
SSA_OTHER_RAW="${SSA_OTHER_RAW:-$HOME/scratch/BraTS/BraTS-Africa/51_OtherNeoplasms}"

GLI_DIR="$DATA_ROOT/data/processed/gli"
SSA_DIR="$DATA_ROOT/data/processed/ssa"
SLICE_DIR="$DATA_ROOT/data/slices"
CKPT_DIR="$DATA_ROOT/checkpoints"
RESULTS_DIR="$DATA_ROOT/results"
LOG_DIR="$DATA_ROOT/logs"
