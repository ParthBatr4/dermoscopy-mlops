# Monitoring Plan (Post-Research Prototype)

> **DISCLAIMER:** RESEARCH PROJECT ONLY — NOT A MEDICAL DEVICE. Do not deploy for clinical patient care.

Even for a shadow-mode research deployment, model reliability degrades under shifting cameras, lighting, populations, and preprocessing bugs. This plan monitors three core signals without storing raw patient uploads:

## 1. Input Drift (No Raw Image Storage)
- **What to track (aggregated rolling windows):**
  - Per-channel mean/variance of normalized input tensors (RGB histogram drift).
  - Image dimensions, aspect ratio, EXIF orientation frequency, and MIME type distribution.
  - Blur proxy (Laplacian variance) and brightness quantiles to catch degraded dermatoscope capture.
  - Metadata missingness rate (`age`, `sex`, `localization`) and OOV category rate.
- **Trigger:** Population Stability Index (PSI) > 0.2 or > 2σ shift vs training-fold baseline stats over a 500-image window.
- **Action:** Inspect capture pipeline / camera calibration; do not blindly auto-retrain on unverified labels.

## 2. Confidence & Calibration Drift
- **What to track:**
  - Rolling distribution of top-1 calibrated probability (`max softmax`) and predictive entropy.
  - Periodic recalibration check once delayed ground-truth labels arrive (ECE, Brier score, NLL).
  - Comparison against validation baseline temperature `T`.
- **Trigger:** Mean entropy shift > +15% relative to CV OOF baseline, or ECE increase > +0.03 on audited sample batch.
- **Action:** Audit for OOD inputs / domain shift; refit temperature scaling on newly audited validation cohort if justified.

## 3. Referral Rate Drift
- **What to track:**
  - Fraction of requests flagged `referral_recommended == true` (entropy >= val-selected threshold).
  - Breakdown by anonymized device/site tag and body-site bucket (when provided).
- **Trigger:** Referral rate deviates by > ±10 percentage points from the validation-selected operating point.
- **Action:** Alert research operators, investigate input corruption/shift, and fall back to human review by default.

## 4. Operational Telemetry & Privacy
- API latency (p50, p95, p99), error rate (400/413/415/503), and model checksum/version.
- **Zero persistence guarantee:** Uploaded images are processed strictly in memory (`io.BytesIO`) and discarded immediately after inference.
