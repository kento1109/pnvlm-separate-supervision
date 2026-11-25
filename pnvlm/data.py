"""Patch loading, nine-view extraction, augmentation, and case-wise splits."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from scipy.ndimage import rotate
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _preserve_csv_id(value) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() in ("", "nan", "none", "<na>"):
        return ""
    return text


def random_crop2d(
    img: np.ndarray,
    crop_size: int = 50,
    jitter: int = 0,
    offset: Optional[tuple] = None,
) -> np.ndarray:
    """Crop a square around the center. ``jitter`` shifts the window in pixels."""
    h, w = img.shape[:2]
    if h < crop_size or w < crop_size:
        pad_h = max(0, crop_size - h)
        pad_w = max(0, crop_size - w)
        img = np.pad(
            img,
            ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
            mode="constant",
            constant_values=0.0,
        )
        h, w = img.shape[:2]
    center = np.array([h, w]) // 2
    crop_start = center - crop_size // 2
    if offset is not None:
        crop_start = crop_start + np.asarray(offset, dtype=int)
    elif jitter != 0:
        crop_start = crop_start + np.random.randint(-jitter, jitter + 1, size=2)
    crop_start = np.clip(crop_start, 0, np.array([h, w]) - crop_size)
    crop_end = crop_start + crop_size
    cropped = img[crop_start[0] : crop_end[0], crop_start[1] : crop_end[1]].copy()
    if cropped.shape[:2] != (crop_size, crop_size):
        raise RuntimeError(f"crop shape {cropped.shape} != {(crop_size, crop_size)}")
    return cropped


def volume_to_nine_directions(img: np.ndarray) -> list[np.ndarray]:
    """Three orthogonal center slices plus six slices from 45-degree rotations.

    ``img`` is (Z, Y, X). Rotations use ``scipy.ndimage.rotate`` defaults
    except ``reshape=False``.
    """
    if img.ndim != 3:
        raise ValueError(f"expected a 3D volume, got ndim={img.ndim}")
    cz = img.shape[0] // 2
    cy = img.shape[1] // 2
    cx = img.shape[2] // 2
    views = [
        img[cz, :, :].copy(),
        img[:, cy, :].copy(),
        img[:, :, cx].copy(),
    ]
    rotated_zx = rotate(img, 45, axes=(0, 2), reshape=False)
    rotated_yx = rotate(img, 45, axes=(1, 2), reshape=False)
    rotated_zy = rotate(img, 45, axes=(0, 1), reshape=False)
    views.extend(
        [
            rotated_zx[cz, :, :].copy(),
            rotated_zx[:, :, cx].copy(),
            rotated_zy[cz, :, :].copy(),
            rotated_zy[:, cy, :].copy(),
            rotated_yx[:, cy, :].copy(),
            rotated_yx[:, :, cx].copy(),
        ]
    )
    return views


class MedicalTransform:
    """Horizontal flip, small rotation, intensity shift, and Gaussian noise."""

    def __init__(self, aug_cfg: dict):
        self.hflip_prob = float(aug_cfg["hflip_prob"])
        self.angle_range = list(aug_cfg["angle_range"])
        self.intensity_shift = list(aug_cfg["intensity_shift"])
        self.intensity_shift_prob = float(aug_cfg["intensity_shift_prob"])
        self.noise_std = float(aug_cfg["noise_std"])
        self.noise_prob = float(aug_cfg["noise_prob"])

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() < self.hflip_prob:
            image = TF.hflip(image)
        angle = random.uniform(self.angle_range[0], self.angle_range[1])
        image = TF.rotate(image, angle)
        if random.random() < self.intensity_shift_prob:
            image = image + random.uniform(self.intensity_shift[0], self.intensity_shift[1])
        if random.random() < self.noise_prob:
            image = image + torch.randn_like(image) * self.noise_std
        return torch.clamp(image, 0, 1)


def build_transform(cfg: dict, *, deterministic: bool = False):
    """ImageNet normalization. Training adds ``MedicalTransform`` unless deterministic."""
    normalize = cfg["data"]["normalize"]
    image_size = tuple(cfg["data"]["image_size"])
    steps = [transforms.Lambda(lambda x: torch.from_numpy(x).permute(2, 0, 1).float())]
    if not deterministic:
        steps.append(MedicalTransform(cfg["augmentation"]))
    steps.extend(
        [
            transforms.Resize(image_size, antialias=True),
            transforms.Normalize(mean=list(normalize["mean"]), std=list(normalize["std"])),
        ]
    )
    return transforms.Compose(steps)


class NodulePatchDataset(Dataset):
    """One nodule volume becomes a bag of nine views.

    CSV columns ``fold_id`` and ``fold_0`` ... ``fold_4`` are loaded with the
    table and are not used to assign train or validation rows.
    """

    def __init__(
        self,
        csv_file: str,
        patch_dir: str,
        attribute_names: list[str],
        transform=None,
        nine_views_crop_size: int = 50,
        nine_views_jitter: int = 5,
        eval_mode: bool = False,
    ):
        self.metadata = pd.read_csv(
            csv_file,
            converters={"case_id": _preserve_csv_id, "nodule_id": _preserve_csv_id},
        )
        self.patch_dir = patch_dir
        self.attribute_names = list(attribute_names)
        self.transform = transform
        self.nine_views_crop_size = nine_views_crop_size
        self.nine_views_jitter = nine_views_jitter
        self.eval_mode = eval_mode
        self._sphericity_label_offset = 0
        if "sphericity" in self.attribute_names and "sphericity_label" in self.metadata.columns:
            present = self.metadata["sphericity_label"].dropna()
            if len(present) > 0:
                as_int = present.astype(int)
                if (not bool((as_int == 0).any())) and int(as_int.min()) >= 1 and int(as_int.max()) == 2:
                    self._sphericity_label_offset = 1

    def __len__(self) -> int:
        return len(self.metadata)

    def _resolve_patch_path(self, row: pd.Series) -> str:
        if "file_name" in row.index:
            return os.path.join(self.patch_dir, row["file_name"])
        if "file_path" in row.index:
            path = row["file_path"]
            return path if os.path.isabs(path) else os.path.join(self.patch_dir, path)
        raise KeyError("metadata CSV needs a file_name or file_path column")

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.ndim == 3 and image.shape[0] == 3:
            image = image.transpose(1, 2, 0)
        if self.transform is not None:
            return self.transform(image)
        return torch.from_numpy(image.transpose(2, 0, 1)).float()

    def __getitem__(self, idx: int) -> dict:
        row = self.metadata.iloc[idx]
        patch_path = self._resolve_patch_path(row)
        raw = np.load(patch_path)
        labels = []
        scores = []
        soft_labels = []
        for attr in self.attribute_names:
            label = row.get(f"{attr}_label", -1)
            label = -1 if pd.isna(label) else int(label)
            if attr == "sphericity" and label >= 0 and self._sphericity_label_offset:
                label -= self._sphericity_label_offset
            labels.append(label)
            score = row.get(f"{attr}_score", 0.0)
            scores.append(0.0 if pd.isna(score) else float(score))
            soft = row.get(f"{attr}_soft_label", np.nan)
            if pd.isna(soft):
                soft = float(max(label, 0))
            soft_labels.append(float(soft))

        if raw.ndim != 3 or raw.shape[0] == 3:
            raise ValueError(f"expected a 3D nodule volume, got shape {raw.shape} at {patch_path}")
        jitter = 0 if self.eval_mode else self.nine_views_jitter
        views = [
            random_crop2d(view, crop_size=self.nine_views_crop_size, jitter=jitter)
            for view in volume_to_nine_directions(raw)
        ]
        images = [self._to_tensor(view) for view in views]
        nodule_id = row["nodule_id"] if "nodule_id" in row.index else ""
        return {
            "images": images,
            "label": torch.tensor(labels, dtype=torch.long),
            "score": torch.tensor(scores, dtype=torch.float32),
            "soft_label": torch.tensor(soft_labels, dtype=torch.float32),
            "case_id": _preserve_csv_id(row.get("case_id", "")),
            "file_name": os.path.basename(patch_path),
            "nodule_id": "" if pd.isna(nodule_id) else nodule_id,
            "num_instances": len(images),
        }


def collate_bag_batch(batch: list[dict]) -> dict:
    """Stack a batch of nine-view bags into ``image`` [B, K, C, H, W]."""
    max_k = max(sample["num_instances"] for sample in batch)
    channels, height, width = batch[0]["images"][0].shape
    ref = batch[0]["images"][0]
    images = torch.zeros(len(batch), max_k, channels, height, width, dtype=ref.dtype)
    mil_mask = torch.zeros(len(batch), max_k, dtype=torch.float32)
    for i, sample in enumerate(batch):
        for j, image in enumerate(sample["images"]):
            images[i, j].copy_(image)
        mil_mask[i, : len(sample["images"])] = 1.0
    return {
        "image": images,
        "mil_mask": mil_mask,
        "label": torch.stack([sample["label"] for sample in batch]),
        "score": torch.stack([sample["score"] for sample in batch]),
        "soft_label": torch.stack([sample["soft_label"] for sample in batch]),
        "case_id": [sample["case_id"] for sample in batch],
        "file_name": [sample["file_name"] for sample in batch],
        "nodule_id": [sample["nodule_id"] for sample in batch],
        "num_instances": [sample["num_instances"] for sample in batch],
    }


def group_kfold_indices(groups, n_splits: int = 5, fold: int = 0, seed: int = 42):
    """GroupKFold after shuffling unique group ids with ``RandomState(seed)``."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or len(groups) == 0:
        raise ValueError("groups must be a non-empty 1D array")
    unique = np.unique(groups)
    shuffled = unique.copy()
    np.random.RandomState(seed).shuffle(shuffled)
    rank = {group: i for i, group in enumerate(shuffled)}
    groups_for_split = np.array([rank[group] for group in groups], dtype=np.int64)
    splitter = GroupKFold(n_splits=n_splits)
    for i, (train_idx, valid_idx) in enumerate(
        splitter.split(np.arange(len(groups)), groups=groups_for_split)
    ):
        if i == fold:
            return train_idx, valid_idx
    raise ValueError(f"fold must be in [0, {n_splits - 1}], got {fold}")


def split_fold(dataset: NodulePatchDataset, valid_dataset: NodulePatchDataset, cfg: dict, fold: int):
    """Split on ``case_id``. CSV fold columns are ignored."""
    if "case_id" not in dataset.metadata.columns:
        raise ValueError("metadata CSV needs a case_id column")
    groups = dataset.metadata["case_id"].fillna("__missing_group__").astype(str).values
    train_idx, valid_idx = group_kfold_indices(
        groups,
        n_splits=int(cfg["cv_n_splits"]),
        fold=fold,
        seed=int(cfg["seed"]),
    )
    return Subset(dataset, train_idx), Subset(valid_dataset, valid_idx)


def malignancy_sample_weights(train_ds: Subset, dataset: NodulePatchDataset, column: str) -> list[float]:
    """Weight ``1/sqrt(n_b)`` for malignancy scores rounded into bins 1..5."""
    if column not in dataset.metadata.columns:
        raise ValueError(f"sampler column {column!r} is missing from the metadata CSV")
    buckets = []
    for idx in train_ds.indices:
        value = dataset.metadata.iloc[idx].get(column, np.nan)
        if pd.isna(value):
            buckets.append(None)
            continue
        try:
            bucket = int(round(float(value)))
        except (TypeError, ValueError):
            buckets.append(None)
            continue
        buckets.append(max(1, min(5, bucket)))
    counts = {k: 0 for k in range(1, 6)}
    for bucket in buckets:
        if bucket is not None:
            counts[bucket] += 1
    inv_sqrt = {k: 1.0 / np.sqrt(max(counts[k], 1)) for k in range(1, 6)}
    weights = [1.0 if bucket is None else float(inv_sqrt[bucket]) for bucket in buckets]
    print(
        "Malignancy sampler (round score to 1..5, w=1/sqrt(n_b)): "
        + " ".join(f"{k}:{counts[k]}" for k in range(1, 6))
        + f" n={len(weights)}"
    )
    return weights


def build_dataloaders(cfg: dict, train_ds: Subset, valid_ds: Subset, sample_weights):
    workers = int(cfg["train"]["num_workers"])
    batch_size = int(cfg["train"]["batch_size"])
    multiplier = float(cfg["train"]["sampler_num_samples_multiplier"])
    num_samples = max(1, int(round(len(sample_weights) * multiplier)))
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float),
        num_samples=num_samples,
        replacement=True,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        collate_fn=collate_bag_batch,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_bag_batch,
    )
    return train_loader, valid_loader
