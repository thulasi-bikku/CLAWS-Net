"""Manifest loading and patient-level data splitting (no PyTorch dependency)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def load_manifest(path):
    df = pd.read_csv(path)
    need = {"path", "pid", "label"}
    assert need <= set(df.columns), f"manifest needs columns {need}"
    if "subtype" not in df.columns:
        df["subtype"] = -1
    df["subtype"] = df["subtype"].fillna(-1).astype(int)
    return df


def patient_holdout_split(df, train=0.70, val=0.15, test=0.15, seed=42):
    """Patient-level, stratified train/val/test split (manuscript protocol: 70/15/15).

    A patient is labelled malignant if any of the patient's nodules is malignant; patients are shuffled
    and divided inside each stratum, so that no patient appears in more than one split."""
    assert abs(train + val + test - 1.0) < 1e-6
    rng = np.random.default_rng(seed)
    pat = df.groupby("pid")["label"].max()
    parts = {"train": [], "val": [], "test": []}
    for lab in sorted(pat.unique()):
        ids = np.array(sorted(pat.index[pat == lab]))
        rng.shuffle(ids)
        n = len(ids)
        n_tr, n_va = int(round(train * n)), int(round(val * n))
        parts["train"] += list(ids[:n_tr]); parts["val"] += list(ids[n_tr:n_tr + n_va]); parts["test"] += list(ids[n_tr + n_va:])
    return tuple(np.where(df["pid"].isin(parts[k]))[0] for k in ("train", "val", "test"))


def patient_folds(df, n_folds=5, seed=42):
    """Patient-wise stratified folds -> list of (train_idx, val_idx, test_idx).
    Fold k: test = fold k, val = fold k+1, train = rest. No patient leaks across splits."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = [te for _, te in sgkf.split(df, df["label"], df["pid"])]
    out = []
    for k in range(n_folds):
        te, va = folds[k], folds[(k + 1) % n_folds]
        tr = np.concatenate([folds[i] for i in range(n_folds) if i not in (k, (k + 1) % n_folds)])
        out.append((tr, va, te))
    return out
