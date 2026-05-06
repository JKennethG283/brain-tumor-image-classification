# Results Log

Track reproducible experiments here.

## Baseline run (SVM notebook)
- Run date: historical notebook run (from `Image_Processing_Assignment_SVM.ipynb`)
- Dataset version/source: Brain tumor MRI folder split used in notebook (`Training` / `Testing`)
- Train command: notebook pipeline (LBP + HOG -> scaling -> PCA -> SVM with tuned parameters)
- Test accuracy: 81.36%
- Class-wise strengths and failure cases:
  - No Tumor: precision 0.92, recall 0.87, f1 0.90
  - Glioma: precision 0.57, recall 0.90, f1 0.70 (high recall, lower precision)
  - Meningioma: precision 0.99, recall 0.50, f1 0.66 (very high precision, low recall)
  - Pituitary: precision 0.97, recall 0.96, f1 0.96
  - Main confusion risk is missed meningioma samples.
- Next improvement step:
  - Rebalance classes and tune SVM/PCA settings to raise meningioma recall while preserving pituitary/no-tumor performance.

## Current status
- Project has been refactored from a Colab-only script to a modular CLI pipeline.
- Metrics output is automatically written to `artifacts/metrics.txt`.
