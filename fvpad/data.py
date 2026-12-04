"""Dataset indexing and subject-disjoint splits for FVPAD-USM, SCUT-SFVD and IDIAP.

Every sample is a dict with keys: path, label (1 = bona fide, 0 = attack),
material (attack material, or "bona_fide"), group (the unit kept together in one split).
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = {".bmp", ".png", ".jpg", ".jpeg"}
INPUT_HW = (64, 192)

FVPAD_MATERIALS = {
    "Glossy photo paper": "glossy",
    "High-quality paper": "hq",
    "Digital Display": "display",
}


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def index_fvpad(root: str | Path) -> list[dict]:
    """FVPAD-USM ROIs: ROIs/Genuine/<finger>/ and ROIs/Fake/<material>/<finger>/.

    Finger folders are numbered 0001-0120, four consecutive fingers per subject,
    so subject = (finger - 1) // 4. The group is the subject.
    """
    root = Path(root)
    roi = root / "ROIs" if (root / "ROIs").is_dir() else root
    samples = []
    for finger_dir in sorted((roi / "Genuine").iterdir()):
        if finger_dir.is_dir():
            subject = (int(finger_dir.name) - 1) // 4
            for p in _images(finger_dir):
                samples.append(dict(path=str(p), label=1, material="bona_fide", group=subject))
    for folder, material in FVPAD_MATERIALS.items():
        for finger_dir in sorted((roi / "Fake" / folder).iterdir()):
            if finger_dir.is_dir():
                subject = (int(finger_dir.name) - 1) // 4
                for p in _images(finger_dir):
                    samples.append(dict(path=str(p), label=0, material=material, group=subject))
    return samples


def index_scut(root: str | Path) -> list[dict]:
    """SCUT-SFVD: <part>/{real,spoof}/<subject>/<subject>_*.bmp for every part folder.

    The distributed train/dev/test folders are pooled and re-split by subject,
    so the subject number (first field of the file name) is the group.
    """
    root = Path(root)
    samples = []
    for part in sorted(p for p in root.iterdir() if p.is_dir() and p.name in {"train", "dev", "test"}):
        for kind, label in (("real", 1), ("spoof", 0)):
            for subj_dir in sorted((part / kind).iterdir()):
                if subj_dir.is_dir() and subj_dir.name.isdigit():
                    for p in _images(subj_dir):
                        samples.append(dict(path=str(p), label=label,
                                            material="bona_fide" if label else "print",
                                            group=int(p.name.split("_")[0])))
    return samples


def index_idiap(root: str | Path) -> list[dict]:
    """IDIAP cropped ROIs: bf.<n>.png (bona fide) and pa.<n>.png (attack) in one folder.

    The copy used here carries no client identifiers, so the group is the image
    index n: bona fide image n and attack image n always go to the same split.
    This is image-disjoint, not subject-disjoint (see the README).
    """
    root = Path(root)
    folder = root / "Fingervein_Cropped" / "all" if (root / "Fingervein_Cropped").is_dir() else root
    samples = []
    for p in _images(folder):
        m = re.fullmatch(r"(bf|pa)\.(\d+)", p.stem)
        if m:
            label = 1 if m.group(1) == "bf" else 0
            samples.append(dict(path=str(p), label=label,
                                material="bona_fide" if label else "print", group=int(m.group(2))))
    return samples


INDEXERS = {"fvpad": index_fvpad, "scut": index_scut, "idiap": index_idiap}
SHORT_SIDE = {"fvpad": 59, "scut": None, "idiap": None}


def split_groups(samples: list[dict], seed: int, fractions=(0.6, 0.2, 0.2)) -> dict[str, list[dict]]:
    """Shuffle the groups with `seed` and cut them 60/20/20 into train/val/test."""
    groups = sorted({s["group"] for s in samples})
    random.Random(seed).shuffle(groups)
    n = len(groups)
    n_train = round(fractions[0] * n)
    n_val = round(fractions[1] * n)
    assign = {g: "train" for g in groups[:n_train]}
    assign.update({g: "val" for g in groups[n_train:n_train + n_val]})
    assign.update({g: "test" for g in groups[n_train + n_val:]})
    out = {"train": [], "val": [], "test": []}
    for s in samples:
        out[assign[s["group"]]].append(s)
    return out


def load_image(path: str, short_side: int | None = None) -> torch.Tensor:
    """Greyscale ROI -> landscape -> (optional centre trim) -> 64 x 192 -> 3-channel tensor in [0, 1].

    short_side: trim the short side to this many pixels before resizing. FVPAD-USM uses 59, because
    its display-attack ROIs are 59 px wide and the others 60 px; without the trim the width alone
    would differ between classes.
    """
    img = Image.open(path).convert("L")
    if img.height > img.width:  # ROIs stored upright are turned to landscape
        img = img.transpose(Image.Transpose.ROTATE_90)
    if short_side is not None and img.height > short_side:
        top = (img.height - short_side) // 2
        img = img.crop((0, top, img.width, top + short_side))
    img = img.resize((INPUT_HW[1], INPUT_HW[0]), Image.Resampling.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    return x.unsqueeze(0).repeat(3, 1, 1)


class PADDataset(Dataset):
    """Images are decoded once and kept in memory (the largest set is ~7,200 small ROIs)."""

    def __init__(self, samples: list[dict], transform=None, short_side: int | None = None):
        self.samples = samples
        self.images = (torch.stack([load_image(s["path"], short_side) for s in samples])
                       if samples else torch.empty(0))
        self.labels = torch.tensor([s["label"] for s in samples], dtype=torch.long)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i):
        x = self.images[i]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.labels[i]
