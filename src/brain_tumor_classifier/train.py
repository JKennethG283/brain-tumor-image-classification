from __future__ import annotations

from pathlib import Path

import joblib
from sklearn import svm
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

from .data import load_dataset


def train_model(train_dir: str, model_out: str, random_state: int = 42) -> dict[str, float]:
    x, y = load_dataset(train_dir)
    x_train, x_valid, y_train, y_valid = train_test_split(
        x, y, test_size=0.2, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_valid_scaled = scaler.transform(x_valid)

    pca = PCA(0.95, random_state=random_state)
    x_train_pca = pca.fit_transform(x_train_scaled)
    x_valid_pca = pca.transform(x_valid_scaled)

    param_grid = {"C": [0.1, 1, 10], "gamma": ["scale", "auto"], "kernel": ["rbf", "linear"]}
    grid = GridSearchCV(svm.SVC(decision_function_shape="ovr"), param_grid=param_grid, cv=5, n_jobs=-1)
    grid.fit(x_train_pca, y_train)

    model = grid.best_estimator_
    accuracy = float(model.score(x_valid_pca, y_valid))

    output = Path(model_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "pca": pca, "model": model}, output)

    return {"validation_accuracy": accuracy}
