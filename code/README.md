# CLAWS-Net

Reference implementation of **CLAWS-Net: A Contrastive Learning and Adaptive Weighted Segmentation Network for Multi-View Lung Cancer Classification Using CT Scans** (G. R. Reddy, T. Bikku, F. Ullah). The network predicts nodule malignancy and, for malignant nodules, the histological subtype from axial, coronal and sagittal CT views.

## Method overview

| Stage | Implementation | Manuscript |
|---|---|---|
| Lung-field segmentation | `claws_net/preprocess.py` (marker-controlled watershed and morphology), `claws_net/models.py::UNet` (refinement, `scripts/train_seg.py`) | Eqs. 1–2 |
| Edge enhancement and noise reduction | `preprocess.edge_response`, `preprocess.bilateral_denoise`, `preprocess.preprocess_patch` | Eqs. 3–6 |
| Contrastive pre-training | `scripts/pretrain_simclr.py`, `losses.nt_xent`, `augment.simclr_augment` | Eqs. 7–9 |
| Triple-view Res2Net encoder | `models.Res2NetEncoder` (one encoder per view; each view is a 2.5D stack of three slices) | Eqs. 10–12 |
| Cross-View Transformer | `models.CrossViewTransformer` (joint self-attention over the tokens of all views) | Eqs. 13–14 |
| Adaptive weighted discriminative fusion | `models.AWDF` (softmax-normalised region relevance scores) | Eq. 15 |
| Dual-head classifier | `models.DualHead` (sigmoid malignancy head, softmax subtype head) | Eqs. 16–17 |
| Composite loss | `losses.CompositeLoss` (focal + contrastive margin + λ·KL) | Eqs. 18–21 |

All hyper-parameters of the manuscript are stored in `configs/claws_net.yaml`.

## Installation

```bash
git clone https://github.com/Rajanireddi84/Multi_view_lung_cancer_classification.git
cd Multi_view_lung_cancer_classification
pip install -r requirements.txt && pip install -e .
```

## Data

* **LIDC-IDRI** (TCIA, DOI 10.7937/K9/TCIA.2015.LO9QL9SX): configure `~/.pylidcrc` with the path of the downloaded DICOM folder. `scripts/extract_lidc.py` retains nodules of at least 3 mm that were annotated by at least three radiologists; a nodule is labelled malignant if its mean malignancy rating is 3.5 or higher and benign if it is 2.5 or lower. Nodules with intermediate ratings are excluded. Patches of 64×64×64 voxels are cut from volumes resampled to 1 mm isotropic voxels.
* **LUNGx Challenge** (TCIA collection SPIE-AAPM Lung CT Challenge, DOI 10.7937/K9/TCIA.2015.UZLSU3FL): `scripts/prepare_lungx.py` builds the same patch format from the DICOM images and the nodule spreadsheets. Run it with `--preview` and inspect the written preview image to confirm that the nodule coordinates are interpreted correctly. Histological subtype labels are used only where the spreadsheets or pathology reports provide them; all other nodules carry the subtype label −1 and do not contribute to the subtype terms of the loss.

The data are not redistributed with this repository. Please follow the TCIA data-usage licences.

## Usage

```bash
# 1. Pipeline check on synthetic data (CPU, a few minutes). This validates the code path only.
python scripts/make_synthetic.py --out data/synthetic --n 160
python scripts/train.py --manifest data/synthetic/manifest.csv --epochs 2 --workers 0 --out results/smoke

# 2. Full pipeline on the real data
bash scripts/run_all.sh
```

Single steps:

```bash
python scripts/extract_lidc.py --out data/lidc
python scripts/pretrain_simclr.py --manifest data/lidc/manifest.csv --out checkpoints/simclr_encoder.pt
python scripts/train.py --manifest data/lidc/manifest.csv --pretrained checkpoints/simclr_encoder.pt --out results/claws_net
```

Ablation switches of `scripts/train.py`: omit `--pretrained` (no contrastive pre-training), `--views axial` (single view), `--no_awdf` (average pooling instead of AWDF), `--no_ctf` (no Cross-View Transformer). Use `--cv` for patient-wise stratified k-fold cross-validation instead of the 70/15/15 hold-out split.

Evaluation utilities:

* `scripts/evaluate_segmentation.py` computes the Dice similarity coefficient and the Hausdorff distance (mm) of predicted against reference masks.
* `scripts/count_params.py` reports the parameter count and the single-nodule inference time of a configuration.
* `scripts/make_report.py results` collects all `metrics.json` files into `results/summary.md` and `results/all_runs.csv`.

## Evaluation protocol

The data are divided at the patient level into 70 % training, 15 % validation and 15 % test sets, stratified by patient-level malignancy, so that nodules of one patient never occur in more than one subset. The decision threshold is selected on the validation set (Youden index) and then kept fixed for the test set. Early stopping monitors the validation F1-score. Seeds are fixed (`--seed`). Each run directory contains `metrics.json`, the prediction tables, ROC curve, confusion matrices and the training history.

## Figures

`figures/make_figures.py` draws the data figures of the manuscript (600 dpi PNG and PDF) from `figures/paper_results.json`, and `figures/make_diagrams.py` draws the pipeline diagrams. To regenerate the figures from your own runs, replace the values in `paper_results.json` with the contents of `results/all_runs.csv`.

```bash
python figures/make_figures.py --out figures/out
python figures/make_diagrams.py --out figures/out
```

## Tests

```bash
python -m pytest tests -q
```

The pre-processing, metric and data-split tests need only NumPy, SciPy, scikit-image and scikit-learn. The model and loss tests in `tests/test_torch.py` are skipped automatically when PyTorch is not installed.

## Limitations

This is research software and not a medical device; it has not been validated for clinical use. The LUNGx collection is small, so estimates obtained on it have wide confidence intervals, and histological subtype labels are available for only a small subset of the malignant nodules.

## Citation

```
G. R. Reddy, T. Bikku, and F. Ullah, "CLAWS-Net: A Contrastive Learning and Adaptive Weighted Segmentation
Network for Multi-View Lung Cancer Classification Using CT Scans," manuscript submitted for publication, 2026.
```

## Licence

MIT, see `LICENSE`.
