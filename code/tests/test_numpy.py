import numpy as np
from claws_net import preprocess as pp, metrics as M
from claws_net.synthetic import make_nodule


def fake_ct(n=64):
    """body ellipse (soft tissue) containing two air-filled lungs + a nodule."""
    yy, xx = np.mgrid[:256, :256]
    body = ((yy - 128) / 110.0) ** 2 + ((xx - 128) / 120.0) ** 2 < 1
    left = ((yy - 128) / 60.0) ** 2 + ((xx - 85) / 40.0) ** 2 < 1
    right = ((yy - 128) / 60.0) ** 2 + ((xx - 171) / 40.0) ** 2 < 1
    s = np.full((256, 256), -1000.0); s[body] = 40.0; s[left | right] = -850.0
    s[120:130, 160:170] = 30.0   # nodule inside right lung
    return np.stack([s] * n)


def test_window_range():
    x = pp.window_normalize(np.array([-2000, -1000, 400, 3000.]))
    assert x.min() == 0 and x.max() == 1


def test_lung_mask_finds_both_lungs():
    m = pp.lung_mask_slice(fake_ct(1)[0])
    assert m[128, 85] and m[128, 171] and not m[5, 5]
    assert m[125, 165], "juxta/intra-lung nodule must be included in the mask (hole filling)"


def test_patch_pipeline_shapes_and_range():
    hu = pp.crop_center(fake_ct(70), (35, 125, 165), 64)
    p = pp.preprocess_patch(hu)
    assert p.shape == (64, 64, 64) and 0 <= p.min() and p.max() <= 1
    v = pp.extract_views(p)
    assert all(a.shape == (3, 64, 64) for a in v.values())


def test_crop_padding_at_border():
    assert pp.crop_center(np.zeros((10, 10, 10)), (0, 0, 0), 64).shape == (64, 64, 64)


def test_edge_response_peaks_at_step_edge():
    img = np.zeros((64, 64), np.float32); img[:, 32:] = 0.5
    e = pp.edge_response(img, 1.0)
    assert abs(e[:, 31:33]).max() > 0.1 and abs(e[:, :20]).max() < 1e-3


def test_bilateral_preserves_step_edge():
    img = np.zeros((32, 32), np.float32); img[:, 16:] = 0.8
    rng = np.random.default_rng(0); noisy = np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1).astype(np.float32)
    out = pp.bilateral_denoise(noisy, 2.0, 0.1)
    assert out.shape == img.shape and out[:, 18:].mean() - out[:, :14].mean() > 0.6


def test_metrics():
    y = np.array([0, 0, 1, 1]); p = np.array([.1, .4, .6, .9])
    m = M.binary_metrics(y, p)
    assert m["auc"] == 1.0 and m["accuracy"] == 1.0 and m["sensitivity"] == 1.0
    assert 0.4 <= M.youden_threshold(y, p) <= 0.9
    s = M.subtype_metrics([0, 1, -1, 2], [0, 1, 0, 1]); assert s["n"] == 3


def test_synthetic_separable():
    rng = np.random.default_rng(0)
    b = make_nodule(rng, 0, -1).astype(float); m = make_nodule(rng, 1, 0).astype(float)
    assert (m > 0.3).sum() > (b > 0.3).sum()


def test_dice_and_hausdorff():
    a = np.zeros((20, 20, 20), bool); a[5:15, 5:15, 5:15] = True
    assert M.dice_coefficient(a, a) > 0.999 and M.hausdorff_distance(a, a) == 0.0
    b = np.roll(a, 2, axis=0)
    assert 0.7 < M.dice_coefficient(a, b) < 0.9 and abs(M.hausdorff_distance(a, b) - 2.0) < 0.5
    assert abs(M.hausdorff_distance(a, b, spacing=2.0) - 2 * M.hausdorff_distance(a, b)) < 1e-6


def test_feature_diversity_and_imbalance_score():
    assert M.feature_diversity(np.ones((5, 4))) < 1e-9
    eye = np.eye(4); assert abs(M.feature_diversity(eye) - 0.5) < 1e-9
    assert abs(M.imbalance_score([0, 0, 1, 1], [0, 1, 1, 1]) - np.sqrt(0.5)) < 1e-9


def test_patient_holdout_split_has_no_leakage():
    import pandas as pd
    from claws_net.splits import patient_holdout_split
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"pid": [f"P{i // 3}" for i in range(300)], "label": (np.arange(300) // 3 % 2)})
    tr, va, te = patient_holdout_split(df, 0.7, 0.15, 0.15, seed=3)
    sets = [set(df.iloc[i].pid) for i in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(tr) + len(va) + len(te) == len(df) and abs(len(tr) / len(df) - 0.7) < 0.05
    for idx in (tr, va, te): assert 0.3 < df.iloc[idx].label.mean() < 0.7
