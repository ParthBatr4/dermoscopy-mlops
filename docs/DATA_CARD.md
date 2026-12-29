# Data Card — Dermoscopy Pipeline Datasets

> **DISCLAIMER:** RESEARCH PROJECT ONLY — NOT A MEDICAL DEVICE.

## 1. Real Target Dataset (HAM10000 — External Download Required)
- **Official source:** Harvard Dataverse (`doi:10.7910/DVN/DBW86T`) / ISIC Archive (2018 Task 3).
- **Citation:** Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.* Scientific Data, 5, 180161.
- **Expected local path:** `data/raw/ham10000/HAM10000_metadata.csv` and `data/raw/ham10000/images/`.
- **Key columns:** `lesion_id` (grouping key, NEVER a feature), `image_id` (ID, NEVER a feature), `dx` (7-class label), `dx_type` (slice audit only, NEVER a feature), `age`, `sex`, `localization` (optional multimodal metadata).
- **Grouping & leakage risk:** Multiple images often belong to the same `lesion_id`. Naive image-level splitting leaks identical lesions across train and validation. This repository enforces `StratifiedGroupKFold` on `lesion_id` for both the outer held-out test split and inner 5-fold CV.
- **External validation:** Place an independent dermoscopy dataset (e.g., BCN20000 or PAD-UFES-20 mapped to the same label schema) under `data/raw/external/`. Evaluated with zero retraining.
- **Missing labels:** Reliable skin-tone / Fitzpatrick annotations are missing; therefore no skin-tone fairness claims are made.
- **Status in this environment:** Not pre-bundled or downloaded into this repo; raw data directories are gitignored.

## 2. Deterministic Synthetic Benchmark (Built-In)
- **Purpose:** Enables reproducible CI, unit/integration/smoke testing, leakage demonstration, Grad-CAM shortcut audits, and full Phase 1–6 execution without redistributing patient images.
- **Path:** `data/synthetic/` (generated deterministically by `python -m dermoscopy.cli synthetic`).
- **Properties:**
  - Multi-view lesion grouping (2–3 views per `lesion_id`) so naive vs grouped split leakage is genuinely testable.
  - HAM10000-like class imbalance and ~4% missing `age` values.
  - Injects controllable shortcut artifacts (`has_ruler`, `has_ink`, `has_hair`, `has_vignette`), mildly correlated with `mel`/`bcc`, for automated Grad-CAM audit testing.
  - Includes a color/contrast-shifted external split (`external_metadata.csv`, `external_images/`) to exercise zero-retraining external validation.
- **Warning:** Every report, artifact JSON, and plot generated from synthetic data is explicitly labeled `[SYNTHETIC BENCHMARK]` / `is_synthetic: true`. Never cite synthetic accuracy as clinical performance.
