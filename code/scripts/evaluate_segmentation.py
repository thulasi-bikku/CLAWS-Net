"""Dice similarity coefficient and Hausdorff distance (mm) of predicted vs. reference lung/ROI masks.
Usage: python scripts/evaluate_segmentation.py --pred masks_pred/ --ref masks_ref/ [--spacing 1.0]
Both folders hold one .npy file (binary mask) per case with identical file names; volumes are assumed
to be resampled to isotropic voxels of the given spacing (1 mm in the manuscript)."""
import argparse, glob, os
import numpy as np
from claws_net.metrics import dice_coefficient, hausdorff_distance

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True); ap.add_argument("--ref", required=True); ap.add_argument("--spacing", type=float, default=1.0)
a = ap.parse_args()
dsc, hd = [], []
for f in sorted(glob.glob(os.path.join(a.pred, "*.npy"))):
    r = os.path.join(a.ref, os.path.basename(f))
    if not os.path.exists(r):
        continue
    p, t = np.load(f) > 0, np.load(r) > 0
    dsc.append(dice_coefficient(p, t)); hd.append(hausdorff_distance(p, t, a.spacing))
print(f"cases: {len(dsc)} | DSC {np.nanmean(dsc):.4f} +/- {np.nanstd(dsc):.4f} | HD {np.nanmean(hd):.2f} +/- {np.nanstd(hd):.2f} mm")
