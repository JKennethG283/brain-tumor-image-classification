from __future__ import annotations

import cv2
import numpy as np
from skimage import exposure
from skimage.feature import hog, local_binary_pattern


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    return cv2.equalizeHist(image)


def extract_lbp_features(image: np.ndarray, points: int = 8, radius: int = 1) -> np.ndarray:
    lbp = local_binary_pattern(image, P=points, R=radius, method="uniform")
    return lbp.flatten()


def extract_hog_features(image: np.ndarray) -> np.ndarray:
    features, _ = hog(
        image,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        orientations=9,
        block_norm="L2-Hys",
        visualize=True,
    )
    return features


def transform_image_to_features(image: np.ndarray) -> np.ndarray:
    image = cv2.resize(image, (64, 64))
    image_eq = histogram_equalization(image)
    lbp_features = extract_lbp_features(image_eq)
    hog_features = extract_hog_features(image_eq)
    return np.concatenate([lbp_features, hog_features])


def hog_visualization(image: np.ndarray) -> np.ndarray:
    _, hog_image = hog(
        image,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        orientations=9,
        block_norm="L2-Hys",
        visualize=True,
    )
    return exposure.rescale_intensity(hog_image, in_range=(0, 10))
