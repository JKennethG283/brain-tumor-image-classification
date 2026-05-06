from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .features import transform_image_to_features

CLASS_NAMES = ["glioma", "meningioma", "pituitary", "notumor"]


def load_dataset(data_dir: str | Path, class_names: Sequence[str] = CLASS_NAMES) -> tuple[np.ndarray, np.ndarray]:
    data_dir = Path(data_dir)
    features: list[np.ndarray] = []
    labels: list[int] = []

    for label, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        if not class_dir.exists():
            continue

        for image_path in class_dir.glob("*"):
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            features.append(transform_image_to_features(image))
            labels.append(label)

    if not features:
        raise ValueError(f"No images found under {data_dir}.")

    return np.array(features), np.array(labels)
