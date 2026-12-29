# Model Card — Dermoscopy Research Classifier

> **DISCLAIMER:** RESEARCH PROJECT ONLY — NOT A MEDICAL DEVICE. Outputs are for academic research and software benchmarking only and must not be used for clinical diagnosis, treatment, or patient triage.

## 1. Model Details
- **Architecture family:** Modular PyTorch vision classifier supporting `tiny_cnn` (CI/smoke), `resnet18`, `convnext_tiny`, `swin_tiny`, plus multimodal late fusion (`image embedding + age/sex/localization MLP`).
- **Foundation model probe:** Optional frozen-feature linear probe wrapper for **PanDerm** (`SiyuanYan1/PanDerm`).
  - **License check:** `CC-BY-NC-4.0` / `CC-BY-NC-ND-4.0` (non-commercial academic research only; gated registration required).
  - **Pretraining overlap check:** Public community reports (`SiyuanYan1/PanDerm#17`) flag potential overlap between base PanDerm pretraining corpora and HAM10000 / DermaMNIST. Linear-probe benchmarks on HAM10000 must be flagged as potentially optimistically biased unless checkpoint pretraining manifest exclusion is independently verified.
- **Calibration & selective prediction:** Post-hoc temperature scaling fit strictly on validation out-of-fold logits; entropy, max-softmax, and MC Dropout uncertainty scoring with validation-only referral threshold selection.
- **Task:** 7-class pigmented skin lesion classification (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`), tracking melanoma (`mel`) sensitivity and specificity.
- **Selection metric:** Balanced accuracy (screened on 2 folds, finalists confirmed on 5 folds).

## 2. Intended Use & Out-of-Scope Uses
- **Intended use:** Reproducible MLOps research benchmark demonstrating leakage prevention, reliability evaluation, calibration, selective prediction, ONNX export, and safe API/UI serving patterns.
- **Out-of-scope:** Any real clinical screening, diagnosis, patient triage, commercial deployment (especially with CC-BY-NC foundation weights), or dermatologic advice.

## 3. Training & Serving Skew Prevention
- A single shared NumPy/Pillow preprocessing module (`src/dermoscopy/data/preprocessing.py`) handles image decoding, EXIF transpose, bilinear resize, normalization, and tabular encoding across validation, held-out testing, ONNX parity checks, FastAPI serving, and Streamlit UI.
- Forbidden features (`dx_type`, `lesion_id`, `image_id`) are blocked both by Pydantic config validation and by a runtime guard in `TabularPreprocessor`.
- All tabular imputation medians, scalers, and category vocabularies are fitted strictly on training folds.

## 4. Known Limitations & Fairness Caveats
- **Skin-tone fairness:** No fairness claims are made across skin tones because HAM10000 and the synthetic benchmark lack reliable Fitzpatrick/skin-tone annotations.
- **Shortcut learning risk:** Dermoscopic images commonly contain rulers, ink markings, hair, and circular vignettes. The pipeline audits border attention concentration and prediction-rate differences across artifact flags via Grad-CAM.
- **Distribution shift:** Performance can degrade across hospitals, dermatoscopes, lighting, and JPEG compression levels. External validation runs without retraining.
- **Synthetic mode:** Whenever `is_synthetic=True`, all reported metrics measure pipeline correctness on procedurally generated patches, **not** clinical accuracy.
