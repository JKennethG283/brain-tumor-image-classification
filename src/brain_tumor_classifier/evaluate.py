from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, classification_report

from .data import CLASS_NAMES, load_dataset


def evaluate_model(model_path: str, test_dir: str) -> dict[str, str | float]:
    bundle = joblib.load(model_path)
    x_test, y_test = load_dataset(test_dir)

    x_scaled = bundle["scaler"].transform(x_test)
    x_pca = bundle["pca"].transform(x_scaled)
    y_pred = bundle["model"].predict(x_pca)

    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "report": classification_report(y_test, y_pred, target_names=CLASS_NAMES),
    }


def save_metrics(metrics: dict[str, str | float], output_path: str) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f"accuracy: {metrics['accuracy']}\n\n{metrics['report']}\n", encoding="utf-8")
