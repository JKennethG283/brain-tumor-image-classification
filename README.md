# Brain Tumor Detection (Classical CV + SVM)

Production-oriented machine learning project for multi-class MRI brain tumor classification using handcrafted image features (LBP + HOG) and an SVM classifier.

## Key results
- Baseline notebook test accuracy: **81.36%**.
- Strong class performance on **Pituitary** (F1 0.96) and **No Tumor** (F1 0.90).
- Primary error mode is lower **Meningioma recall** (0.50), documented for next-step improvement.

## Why this project matters
- Demonstrates end-to-end ML engineering from raw image folders to inference CLI.
- Uses reproducible training and packaged artifacts (`scaler`, `PCA`, `SVM`).
- Includes CI-ready tests and a modular `src/` architecture.

## Repository structure
- `src/brain_tumor_classifier/` core package (data, features, train, evaluate, predict, CLI)
- `tests/` smoke tests for feature extraction
- `configs/` environment/path examples
- `scripts/` PowerShell run scripts for train/evaluate
- `.github/workflows/ci.yml` lint + test pipeline

## Quickstart
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Train:
```bash
python -m brain_tumor_classifier train --train-dir data/raw/brain_tumor/Training --model-out artifacts/model.joblib
```

Evaluate:
```bash
python -m brain_tumor_classifier evaluate --model-path artifacts/model.joblib --test-dir data/raw/brain_tumor/Testing --metrics-out artifacts/metrics.txt
```

Predict:
```bash
python -m brain_tumor_classifier predict --model-path artifacts/model.joblib --image path/to/mri.jpg
```

## Dataset
Raw MRI data is intentionally excluded from git to keep the repository lightweight and professional.

Expected folder structure:
```text
data/raw/brain_tumor/
  Training/{glioma,meningioma,pituitary,notumor}
  Testing/{glioma,meningioma,pituitary,notumor}
```

To reproduce training/evaluation, download a compatible dataset and place it in the folder layout above.

## Safety and limitations
- Educational/research project; not for clinical diagnosis.
- Performance depends heavily on dataset quality and class balance.
- External validation on independent medical cohorts is required for real-world use.

See `RESULTS.md` for experiment tracking notes.
