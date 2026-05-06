import numpy as np

from brain_tumor_classifier.features import transform_image_to_features


def test_transform_image_to_features_returns_1d_vector() -> None:
    image = np.random.randint(0, 255, size=(64, 64), dtype=np.uint8)
    features = transform_image_to_features(image)
    assert features.ndim == 1
    assert features.shape[0] > 0
