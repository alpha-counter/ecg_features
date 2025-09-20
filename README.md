# QT Interval Analytics Toolkit

  ## Overview

  This project extracts beat-level QT intervals from the PhysioNet QT Database and trains deep learning models to identify prolonged QT intervals. The workflow covers signal cleaning, delineation, regression on continuous QT durations, binary classification, cross-
  validation, ROC analysis, and deployment-ready inference summaries. It targets safety-critical screening, favoring high recall on prolonged QT events while preserving actionable precision.

  ## Features

  - Automated ingestion of QT Database records with quality filtering and beat segmentation.
  - NeuroKit2-powered cleaning, R-peak detection, and delineation with configurable sampling rate.
  - Continuous QT regression via 1D convolutional networks to estimate interval lengths directly.
  - Five-layer CNN classifier with batch normalization, dropout, and class-imbalanced resilience.
  - Stratified cross-validation utilities to benchmark model stability across folds.
  - ROC/AUC computation, threshold sweeping, and calibration guidance for clinical operating points.
  - Inference pipeline producing confusion matrices, precision/recall/F1, and sensitivity-focused summaries.
  - Logging-first design with optional MPS/GPU support for accelerated training.

  ## Prerequisites

  - Python 3.9+ (tested on macOS with Apple M-series hardware).
  - pip or virtualenv for dependency isolation.
  - QT Database records stored locally under a WFDB-compatible directory structure.
  - Recommended packages (install manually or via your preferred environment manager):

    pip install numpy pandas neurokit2 wfdb torch matplotlib scikit-learn
    Add mps/cuda support packages if targeting GPU acceleration.

  ## Data Preparation

  1. Download the PhysioNet QT Database (both .dat and .hea files) to a directory such as ~/wfdb_databases/qtdb.
  2. Set the environment variable QT_ROOT (or rely on the default relative path) so the ingestion CLI can resolve datasets.
  3. Run the data preparation command-line entry point to:
      - Validate the database path.
      - Clean ECG signals.
      - Detect beats and delineate Q and T markers.
      - Export beat-centric windows and QT durations into an in-memory dataset.
  4. Optional: enable visualization flags to generate histograms of QT interval distributions and annotated ECG traces for quick QC.

  Key arguments supported by the CLI:

  - --root-dir (default ./wfdb_databases)
  - --db-name (default qtdb)
  - --fs (default 250 Hz)
  - --pre-seconds / --post-seconds to control window duration around each R-peak.

  ## Training Workflows

  ### Continuous QT Regression

  - Launch the regression trainer entry point to model QT duration directly.
  - Defaults: 100 epochs, batch size 32, Adam optimizer (1e-3), 0.2 s pre- and 0.4 s post-R windows.
  - Output artifacts:
      - PyTorch state dictionary containing regression weights.
      - Line plot of epoch-wise MSE loss.
  - Logging reports batch loss every ten iterations and epoch summaries.

  ### Binary Prolongation Classification

  - Utilize the classifier training entry point to map beat windows to “normal” vs. “prolonged” labels.
  - Binary labels derive from a configurable threshold (default 450 ms).
  - Architecture: five sequential Conv-BN-ReLU-MaxPool-Dropout blocks followed by a linear head.
  - Workflow:
      1. Ingest dataset with the same sampling configuration.
      2. Perform an 80/20 stratified split via PyTorch’s random partitioning.
      3. Train for 100 epochs with BCE-with-logits loss.
      4. Track loss/accuracy on both training and validation sets; plots are saved automatically.
      5. Save the trained classifier weights.

  ### Tips

  - Use PYTORCH_ENABLE_MPS_FALLBACK=1 if running on Apple Silicon for mixed-precision stability.
  - Adjust pre_seconds/post_seconds to capture longer ventricular repolarization tails in atypical rhythms.
  - For class imbalance, consider oversampling, dynamic thresholds, or focal loss adjustments.

  ## Evaluation & Threshold Tuning

  - A dedicated evaluation CLI loads trained weights, performs a stratified shuffle split (default 20% validation), and computes:
      - Confusion matrix.
      - Classification report (precision, recall, F1 for each class).
      - ROC curve and AUC.
      - Metrics across a sweep of sigmoid thresholds (e.g., 0.3–0.7).
  - The evaluation module saves ROC visualizations and prints tabular performance summaries.
  - Use the logged results to choose operational cutoffs balancing sensitivity vs. false alarms.

  ## Cross-Validation

  - Stratified k-fold utility (default 5 folds) trains fresh models per fold and aggregates accuracy, precision, recall, and F1.
  - Key arguments:
      - --folds: number of splits.
      - --epochs: training epochs per fold (default 10 for quick sweeps; increase for deeper convergence).
      - --threshold: sigmoid cutoff applied when aggregating metrics.
  - Output includes per-fold logs and mean ± standard deviation for all metrics, enabling robustness assessments.

  ## Inference & Deployment

  - Inference CLI loads a saved classifier, reuses the data ingestion pipeline, and reports confusion matrices under a chosen probability threshold.
  - Ideal for acceptance testing or monitoring drift on newly collected ECG segments.
  - Integrate into larger systems by serializing the PyTorch model and packaging the preprocessing routines.

  ## Artifacts

  - Pretrained binary classifier checkpoint (PyTorch state dictionary) produced by the training workflow.
  - Regression model checkpoint for continuous QT estimation.
  - Loss, accuracy, and ROC PNG plots generated during training and evaluation.
  - Metrics logs with timestamps for reproducibility.

  ## Configuration Reference

  | Setting | Default | Notes |
  | --- | --- | --- |
  | Sampling rate (fs) | 250 Hz | Match to QT Database default. |
  | Window pre-interval | 0.2 s | Seconds before R-peak in each snippet. |
  | Window post-interval | 0.4 s | Seconds after R-peak. |
  | Prolongation cutoff | 450 ms | Adjustable based on demographic norms. |
  | Batch size | 32 | Applies to all loaders. |
  | Optimizer | Adam | Learning rate 1e-3. |
  | Epochs (trainers) | 100 | Modify via CLI arguments. |
  | Validation split | 0.2 | Used in evaluation/inference utilities. |
  | Random seed | 42 | Guarantees reproducible splits. |
---
### Documented Results (run on 7 August 2025)

  - Validation samples: 17 091 beats.
  - ROC AUC: 0.9821.
  - Threshold 0.5: Accuracy 0.9275, precision 0.9153, recall 0.9150, macro F1 0.9259.
  - Threshold 0.3 (recall-focused): Recall 0.9632, precision 0.8559, macro F1 0.9143.


##
```
2025-08-07 20:47:13,403 INFO     Starting evaluation
2025-08-07 20:47:13,422 INFO     Using Apple MPS
2025-08-07 20:47:13,423 INFO     Found 105 records in qtdb. Using threshold 450.0 ms.
2025-08-07 20:51:01,569 INFO     Total samples collected: 85454
2025-08-07 20:51:01,594 INFO     Validation set: 17091 samples (stratified, seed=42)
```
```
=== Confusion Matrix ===
[[9171  618]
[ 621 6681]]
```
```
=== Classification Report ===
              precision    recall  f1-score   support

   Normal QT     0.9366    0.9369    0.9367      9789
Prolonged QT     0.9153    0.9150    0.9151      7302

    accuracy                         0.9275     17091
   macro avg     0.9260    0.9259    0.9259     17091
weighted avg     0.9275    0.9275    0.9275     17091
```

```
2025-08-07 21:05:53,554 INFO     Starting evaluation with ROC & threshold tuning
2025-08-07 21:05:53,573 INFO     Using Apple MPS
2025-08-07 21:05:53,573 INFO     Found 105 records. QT cutoff = 450.0 ms
2025-08-07 21:09:40,795 INFO     Total samples collected: 85454
2025-08-07 21:09:40,816 INFO     Validation set size: 17091 samples
2025-08-07 21:09:42,548 INFO     Saved ROC curve to roc_curve.png  |  AUC = 0.9821

ROC AUC = 0.9821
```

Threshold | Precision |  Recall   |  F1-score
----------|-----------|-----------|----------
   0.3    |   0.8559  |   0.9632  |  0.9064
   0.4    |   0.8902  |   0.9425  |  0.9156
   0.5    |   0.9153  |   0.9150  |  0.9151
   0.6    |   0.9411  |   0.8755  |  0.9071
   0.7    |   0.9605  |   0.8262  |  0.8883

```
Threshold = 0.3
Recall 96.3 % → miss only ~3.7 % of true prolonged‐QT beats
Precision drops to ~85.6 % → about 14.4 % of flagged beats are false alarms

Threshold = 0.4
Recall 94.3 % → miss ~5.7 %
Precision 89.0 % → only ~11 % false alarms
```

```
2025-08-07 21:25:36,669 INFO     Running inference
2025-08-07 21:25:36,688 INFO     Using Apple MPS
2025-08-07 21:25:36,689 INFO     Found 105 records in qtdb. QT cutoff = 450.0ms
2025-08-07 21:29:24,299 INFO     Total samples collected: 85454
2025-08-07 21:29:24,321 INFO     Validation set: 17091 samples

Using sigmoid cutoff = 0.30
```

```
=== Confusion Matrix ===
[[8605 1184]
[ 269 7033]]
```
```
=== Classification Report ===
              precision    recall  f1-score   support

   Normal QT     0.9697    0.8790    0.9221      9789
Prolonged QT     0.8559    0.9632    0.9064      7302

    accuracy                         0.9150     17091
   macro avg     0.9128    0.9211    0.9143     17091
weighted avg     0.9211    0.9150    0.9154     17091
```

### Interpretation
Catching 96 % of prolonged-QT events—only ~4 % slip through.
False alarms rise: ~12 % of normals get flagged, but in a safety-critical context that’s often an acceptable trade-off.
F1 for prolonged-QT (0.906) remains high, and overall F1 (macro 0.914) is still strong.

This is prioritizing sensitivity for prolonged QT. If 12 % false alarms too noisy, a slightly higher cutoff (e.g. 0.35–0.40) will bring that down—while still keeping recall above ~94 %. But as it stands, threshold = 0.30 gives excellent recall on the dangerous class.

---
![ROC Curve](.images/roc_curve.png "ROC Curve")
---
![Loss over Epochs](.images/loss_curve.png "Loss over Epochs")
---
![Accuracy over Epochs](.images/acc_curve.png "Accuracy over Epochs")