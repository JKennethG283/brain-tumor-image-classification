from __future__ import annotations

import cv2
import joblib

from .data import CLASS_NAMES
from .features import transform_image_to_features


def predict_single_image(model_path: str, image_path: str) -> str:
    bundle = joblib.load(model_path)
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")

    features = transform_image_to_features(image).reshape(1, -1)
    scaled = bundle["scaler"].transform(features)
    reduced = bundle["pca"].transform(scaled)
    pred = int(bundle["model"].predict(reduced)[0])
    return CLASS_NAMES[pred]
