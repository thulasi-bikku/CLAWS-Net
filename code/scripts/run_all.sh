#!/usr/bin/env bash
# End-to-end pipeline: data preparation -> SimCLR pre-training -> CLAWS-Net and ablations -> report.
# Run from the repository root after installing the requirements and downloading LIDC-IDRI (and LUNGx).
set -euo pipefail
LIDC=data/lidc; LUNGX=data/lungx

python scripts/extract_lidc.py --out "$LIDC"
# LUNGx (optional, see README): python scripts/prepare_lungx.py --dicom_root <dir> --xlsx <calibration.xlsx> <test.xlsx> --out "$LUNGX" --preview
MAN="$LIDC/manifest.csv"; [ -f "$LUNGX/manifest.csv" ] && MAN="$MAN $LUNGX/manifest.csv"

python scripts/pretrain_simclr.py --manifest $MAN --out checkpoints/simclr_encoder.pt
EXT=""; [ -f "$LUNGX/manifest.csv" ] && EXT="--external $LUNGX/manifest.csv"
TRAIN="python scripts/train.py --manifest $LIDC/manifest.csv"

$TRAIN $EXT --pretrained checkpoints/simclr_encoder.pt --out results/claws_net
$TRAIN $EXT --out results/abl_no_contrastive
$TRAIN $EXT --pretrained checkpoints/simclr_encoder.pt --views axial --out results/abl_axial_only
$TRAIN $EXT --pretrained checkpoints/simclr_encoder.pt --no_awdf --out results/abl_no_awdf
$TRAIN $EXT --pretrained checkpoints/simclr_encoder.pt --no_ctf --out results/abl_no_ctf

python scripts/make_report.py results
python figures/make_figures.py --out figures/out
python figures/make_diagrams.py --out figures/out
