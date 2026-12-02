# brats-xai-benchmark: Benchmarking Explainable AI for Brain Tumour Segmentation and Classification in African MRI

A systematic benchmark of **explainability under domain shift**: three 2D classifiers and four 3D segmentation models, evaluated zero-shot and domain-adapted from **BraTS-GLI** (source) to **BraTS-Africa** (target), with **Grad-CAM, Grad-CAM++ and RISE** scored for overlap, faithfulness and pointing-game accuracy, not just Dice or AUC.

This repository contains the code for the paper *"Benchmarking Explainable AI for Brain Tumour Segmentation and Classification in African MRI"*, published in the MICCAI 2026 Workshops (MIRASOL).

**Paper:** [Open access PDF](https://papers.miccai.org/miccai-2026-sat/paper/MIRASOL_053.pdf) | [Supplementary material](https://papers.miccai.org/miccai-2026-sat/supp/MIRASOL_053_supp.pdf) | SpringerLink DOI: pending

## Motivation

Deep learning for brain tumour analysis holds significant promise for Sub-Saharan Africa, where specialist neuroradiologists are scarce and MRI infrastructure is limited. But models trained on high-income country datasets are rarely evaluated for explainability on African MRI data, and reporting Dice or AUC alone says nothing about whether a model's attention is actually on the tumour. Curated resources such as BraTS-Africa exist precisely to expose this imbalance, yet prior work targets segmentation accuracy alone. Whether XAI methods retain their reliability under the same distribution shift has not been examined, and this benchmark addresses that gap.

The setting poses three coupled questions: does predictive performance transfer across the domain shift, does explanation quality transfer with it, and can high faithfulness scores be trusted at face value, or do they mask attributions that confidently point at the wrong anatomy?

## Method

A matched, three-part evaluation:

1. **Matched cross-domain benchmark.** 146 training subjects from BraTS-GLI (source, subsampled from the BraTS 2021 training set) are paired with 146 subjects from BraTS-Africa (target: 95 Glioma, 51 Other Neoplasms), balancing cohort size for direct comparison.
2. **Classification and segmentation under domain shift.** Three 2D classifiers (ResNet18, EfficientNet-B0, ViT-Small) are trained on GLI slices and evaluated zero-shot on SSA. Four 3D segmentation models (UNet, Attention UNet, TransUNet, Swin-UNETR) are trained on GLI and then adapted to SSA by full fine-tuning across five cross-validation folds.
3. **XAI evaluation.** Grad-CAM, Grad-CAM++ and RISE are applied to the classifiers; Grad-CAM and Grad-CAM++ to the segmentation models. Explanations are scored by overlap with the tumour mask, faithfulness (the drop in model output when the most salient region is occluded) and pointing-game accuracy (whether peak saliency falls inside the tumour).

## Results

**Zero-shot classification transfer (438 SSA slices):**

| Model | GLI Val AUC | SSA AUC | SSA Bal. Acc. | NCR Recall |
|---|---|---|---|---|
| ResNet18 | 1.000 | 0.653 | 0.500 | 0/47 |
| EfficientNet-B0 | 0.982 | 0.641 | 0.499 | 0/47 |
| **ViT-Small** | 1.000 | 0.642 | **0.597** | **41/47** |

**Segmentation domain adaptation (full fine-tuning, 5-fold CV, mean DSC over WT and TC):**

| Model | Mean ± Std DSC |
|---|---|
| UNet | 0.7330 ± 0.028 |
| Att-UNet | 0.7314 ± 0.011 |
| TransUNet | 0.8142 ± 0.045 |
| **Swin-UNETR** | **0.8411 ± 0.027** |

**Classification XAI (Grad-CAM, 438 SSA slices):**

| Model | Overlap | Faithfulness | Pointing Game |
|---|---|---|---|
| ResNet18 | 0.101 | −0.000 | 0.030 |
| EfficientNet-B0 | 0.196 | 0.002 | 0.244 |
| **ViT-Small** | **0.536** | **0.242** | **0.655** |

Transformer-based architectures consistently outperform CNNs in both cross-domain performance and explanation quality. Critically, high faithfulness does not imply trustworthy explanations: UNet and Attention UNet produce confounded attributions, with near-zero segmentation overlap paired with Grad-CAM faithfulness as high as 0.844. The model is genuinely sensitive to the regions it highlights, but those regions are not the lesion.

Full per-class tables, the segmentation XAI breakdown and fold-level results are in the paper. The headline numbers are also in [`results/key_results.csv`](results/key_results.csv).

## Repository structure

```
.
├── configs/        default settings for each stage (data, classification, segmentation, xai)
├── scripts/        entry points for every step of the pipeline
├── slurm/          SLURM job scripts, shared paths (env.sh) and a submit helper
├── src/
│   ├── data/       BraTS volume dataset and 2D slice dataset
│   ├── models/     classifiers and 3D segmentation models
│   ├── xai/        Grad-CAM, Grad-CAM++, RISE and the XAI metrics
│   ├── eval/       segmentation metrics and losses
│   └── training/   segmentation trainer
├── figures/        figures used in this README
└── results/        headline results from the paper
```

| Step | Script | Purpose |
|---|---|---|
| 1 | `scripts/preprocess.py` | Resample volumes to 128³, z-score normalise, build the GLI split and SSA 5-fold CV |
| 2 | `scripts/domain_audit.py` | Intensity, contrast and tumour volume statistics for GLI vs. SSA |
| 3 | `scripts/extract_slices.py` | One representative axial, coronal and sagittal slice per subject |
| 4 | `scripts/train_classifier.py` | Train a classifier on GLI slices and test zero-shot on SSA |
| 5 | `scripts/run_classification_xai.py` | Grad-CAM, Grad-CAM++ and RISE on the classifiers |
| 6 | `scripts/train_segmentation.py` | Train a 3D segmentation model on GLI |
| 7 | `scripts/adapt_segmentation.py` | Fine-tune on one SSA fold (`full_ft`, also `partial_ft` and `head_only`) |
| 8 | `scripts/run_segmentation_xai.py` | Grad-CAM and Grad-CAM++ on SSA, zero-shot vs. adapted |
| 9 | `scripts/aggregate_adaptation.py`, `scripts/aggregate_segmentation_xai.py`, `scripts/visualise_segmentation_xai.py` | Summary tables and saliency figures |

## Installation

```bash
git clone https://github.com/AondonaMoses/brats-xai-benchmark.git
cd brats-xai-benchmark
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data

Experiments use **BraTS 2021** (GLI, source) and **BraTS-Africa** (SSA, target). Neither dataset is redistributed here; obtain them from their official sources: [BraTS 2021](https://doi.org/10.7937/jc8x-9874), [BraTS-Africa](https://doi.org/10.7937/v8h6-8x67).

- **BraTS-GLI:** 146 training subjects subsampled from the BraTS 2021 training set to match the target domain size, with held-out validation and test subjects. Four co-registered modalities (T1, T1-Gd, T2, T2-FLAIR) with whole tumour (WT), tumour core (TC) and enhancing tumour (ET) annotations.
- **BraTS-Africa:** 146 Sub-Saharan African subjects (95 Glioma, 51 Other Neoplasms) acquired on lower-field-strength scanners, split into five cross-validation folds. ET is excluded from all SSA metrics.
- **2D slices:** the most tumour-informative axial, coronal and sagittal slice per subject (438 slices per domain), labelled ED vs. NCR.

Expected raw layout, one folder per subject:

```
BraTS2021_Training/BraTS2021_00000/BraTS2021_00000_{t1,t1ce,t2,flair,seg}.nii.gz
BraTS-Africa/95_Glioma/BraTS-SSA-00002-000/BraTS-SSA-00002-000-{t1n,t1c,t2w,t2f,seg}.nii.gz
BraTS-Africa/51_OtherNeoplasms/...
```

## Reproduction

Each script takes an optional `--config` file from `configs/`; any flag given on the command line overrides the config value. Run a script with `--help` to see all options.

```bash
DATA=$HOME/xai_data

python scripts/preprocess.py --config configs/data.yaml \
    --gli_raw /path/to/BraTS2021_Training \
    --ssa_raw /path/to/BraTS-Africa/95_Glioma /path/to/BraTS-Africa/51_OtherNeoplasms \
    --gli_out $DATA/processed/gli --ssa_out $DATA/processed/ssa

python scripts/extract_slices.py --config configs/data.yaml \
    --data_dir $DATA/processed/gli --out_dir $DATA/slices/gli \
    --split_file $DATA/processed/gli/splits_gli.json --split train
python scripts/extract_slices.py --config configs/data.yaml \
    --data_dir $DATA/processed/ssa --out_dir $DATA/slices/ssa

# Classification (model: resnet18 | efficientnet | vit)
python scripts/train_classifier.py --config configs/classification.yaml --model vit \
    --gli_manifest $DATA/slices/gli/slice_manifest_train.csv \
    --ssa_manifest $DATA/slices/ssa/slice_manifest.csv \
    --out_dir $DATA/results/exp2
python scripts/run_classification_xai.py --config configs/xai.yaml --model vit \
    --ssa_manifest $DATA/slices/ssa/slice_manifest.csv \
    --ckpt_dir $DATA/results/exp2 --out_dir $DATA/results/exp3

# Segmentation (model: unet | att_unet | transunet | swin_unetr)
python scripts/train_segmentation.py --config configs/segmentation.yaml --model swin_unetr \
    --processed_dir $DATA/processed/gli --checkpoint_dir $DATA/checkpoints/exp4
for FOLD in 0 1 2 3 4; do
    python scripts/adapt_segmentation.py --config configs/segmentation.yaml \
        --model swin_unetr --strategy full_ft --fold $FOLD \
        --ssa_dir $DATA/processed/ssa \
        --pretrained_ckpt $DATA/checkpoints/exp4/swin_unetr_gli_best.pt \
        --checkpoint_dir $DATA/checkpoints/exp5
done
python scripts/run_segmentation_xai.py --config configs/xai.yaml \
    --ssa_dir $DATA/processed/ssa --ckpt_root $DATA/checkpoints --out_dir $DATA/results/exp6
```

### On a SLURM cluster

Set the paths in `slurm/env.sh` (or export them), then submit each stage from the repository root once the previous stage has finished:

```bash
ACCOUNT=def-yourpi bash slurm/submit.sh preprocess
ACCOUNT=def-yourpi bash slurm/submit.sh slices
ACCOUNT=def-yourpi bash slurm/submit.sh exp2        # 3 classifiers
ACCOUNT=def-yourpi bash slurm/submit.sh exp3
ACCOUNT=def-yourpi bash slurm/submit.sh exp4        # 4 segmentation models
ACCOUNT=def-yourpi bash slurm/submit.sh exp5        # 4 models x 3 strategies, 5 folds each
ACCOUNT=def-yourpi bash slurm/submit.sh exp6
ACCOUNT=def-yourpi bash slurm/submit.sh aggregate
```

The job scripts load modules for the Digital Research Alliance of Canada clusters; adjust the `module load` lines for other systems.

## Setup

Experiments were run on the Narval cluster (NVIDIA A100 SXM4 40 GB, SLURM). All seeds are fixed at 42. Default settings for every stage are in `configs/`.

## Citation

```bibtex
@InProceedings{OlaAyo_Benchmarking_MICCAISAT2026,
  author    = {Olabode, Ayotola Hannah and Iorumbur, Aondona Moses and Raymond, Confidence and Onifade, Olufade Williams},
  title     = {{Benchmarking Explainable AI for Brain Tumour Segmentation and Classification in African MRI}},
  booktitle = {Medical Image Computing and Computer Assisted Intervention -- MICCAI 2026 Workshops and Challenges},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  volume    = {LNCS 17265}
}
```

## Acknowledgements

Computing resources were provided by the Digital Research Alliance of Canada ([alliancecan.ca](https://alliancecan.ca)), through the Multimodal Imaging of Neurodegenerative Diseases (MiND) Lab, Montreal Neurological Institute, McGill University, Montreal, Canada.

## License

Released under the MIT License. See [`LICENSE`](LICENSE). BraTS 2021 and BraTS-Africa are subject to their own terms; see the linked dataset pages for details.
