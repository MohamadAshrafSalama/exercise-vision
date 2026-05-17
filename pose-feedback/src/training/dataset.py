"""
Dataset loader for annotated exercise videos.

Each sample is a fixed-length window of keypoint features extracted from
video frames, paired with a multi-label vector indicating which form
errors (if any) are present in that window.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset


class ExerciseFormDataset(Dataset):
    """PyTorch dataset for exercise form-error classification.

    Expects a directory layout:
        data_root/
            annotations.json
            features/
                clip_0001.npy
                clip_0002.npy
                ...

    annotations.json maps clip names to label vectors.
    """

    def __init__(self, data_root, split="train", window_size=60,
                 error_classes=None):
        self.data_root = data_root
        self.window_size = window_size

        ann_path = os.path.join(data_root, "annotations.json")
        with open(ann_path, "r") as f:
            full_annotations = json.load(f)

        # Split assignments stored in annotations
        self.samples = []
        for clip_name, entry in full_annotations.items():
            if entry.get("split", "train") != split:
                continue
            feat_path = os.path.join(data_root, "features", clip_name + ".npy")
            if not os.path.exists(feat_path):
                continue
            self.samples.append({
                "feature_path": feat_path,
                "labels": entry["labels"],
                "clip_name": clip_name,
            })

        if error_classes is None:
            error_classes = self._infer_classes(full_annotations)
        self.error_classes = error_classes
        self.num_classes = len(error_classes)

    def _infer_classes(self, annotations):
        classes = set()
        for entry in annotations.values():
            for label in entry["labels"]:
                classes.add(label)
        return sorted(classes)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        features = np.load(sample["feature_path"])  # (T, D)

        # Pad or truncate to window_size
        T, D = features.shape
        if T < self.window_size:
            pad = np.zeros((self.window_size - T, D), dtype=np.float32)
            features = np.concatenate([features, pad], axis=0)
        else:
            features = features[:self.window_size]

        # Multi-label target
        target = np.zeros(self.num_classes, dtype=np.float32)
        for label in sample["labels"]:
            if label in self.error_classes:
                target[self.error_classes.index(label)] = 1.0

        return (
            torch.from_numpy(features),
            torch.from_numpy(target),
        )


def build_dataloaders(data_root, batch_size=32, window_size=60,
                      num_workers=4):
    """Convenience function to create train/val/test loaders."""
    from torch.utils.data import DataLoader

    train_ds = ExerciseFormDataset(data_root, split="train",
                                   window_size=window_size)
    val_ds = ExerciseFormDataset(data_root, split="val",
                                 window_size=window_size,
                                 error_classes=train_ds.error_classes)
    test_ds = ExerciseFormDataset(data_root, split="test",
                                  window_size=window_size,
                                  error_classes=train_ds.error_classes)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)

    return train_loader, val_loader, test_loader
