import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augment import augment_patch3d, simclr_augment
from .preprocess import extract_views
from .splits import load_manifest, patient_folds, patient_holdout_split  # noqa: F401  (re-exported)

VIEWS = ("axial", "coronal", "sagittal")


class NoduleDataset(Dataset):
    """Returns dict(views=[3 x (3,H,W)], label, subtype). Patches stored as npz['patch'] (Z,Y,X) in [0,1]."""

    def __init__(self, df, root, views=VIEWS, offsets=(-4, 0, 4), train=False):
        self.df, self.root, self.views, self.offsets, self.train = df.reset_index(drop=True), root, views, offsets, train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        patch = torch.from_numpy(np.load(os.path.join(self.root, r["path"]))["patch"].astype(np.float32))
        if self.train:
            patch = augment_patch3d(patch)
        v = extract_views(patch.numpy(), self.offsets)
        return {"views": [torch.from_numpy(np.ascontiguousarray(v[n])) for n in self.views],
                "label": int(r["label"]), "subtype": int(r["subtype"])}


class ContrastiveDataset(Dataset):
    """Unlabelled SimCLR data: a random view of a nodule patch -> two augmented copies."""

    def __init__(self, df, root, offsets=(-4, 0, 4)):
        self.df, self.root, self.offsets = df.reset_index(drop=True), root, offsets

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        patch = np.load(os.path.join(self.root, self.df.iloc[i]["path"]))["patch"].astype(np.float32)
        v = extract_views(patch, self.offsets)
        x = torch.from_numpy(np.ascontiguousarray(v[VIEWS[np.random.randint(3)]]))
        return simclr_augment(x), simclr_augment(x)


def collate(batch):
    n_views = len(batch[0]["views"])
    return {"views": [torch.stack([b["views"][k] for b in batch]) for k in range(n_views)],
            "label": torch.tensor([b["label"] for b in batch]),
            "subtype": torch.tensor([b["subtype"] for b in batch])}
