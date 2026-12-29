# Resume Bullets & Interview Preparation

> **HONESTY NOTE:** The bullets below contain **only verified engineering facts and real measured outputs**. Replace any `[PENDING REAL HAM10000 RUN]` placeholder with actual logged numbers only *after* running `python -m dermoscopy.cli all --config configs/ham10000.yaml` on the real dataset. Never cite synthetic benchmark scores as clinical results.

## Three Resume Bullets (Grounded in Real Work)

1. **Leak-Free Dermoscopy MLOps Pipeline:** Engineered a modular, typed Python/PyTorch research pipeline (`src/dermoscopy/`) with single-entry-point idempotent CLI stages (`audit`, `split`, `leakage`, `ablate`, `train`, `evaluate`, `export`, `report`), lesion-grouped `StratifiedGroupKFold` splitting with automated zero-overlap assertions, SHA-256 data manifests, MLflow tracking, `ruff`/`mypy`/`pytest` CI on GitHub Actions, and a `dx_type`/`lesion_id`/`image_id` forbidden-feature guard.
2. **Reliability, Calibration & Selective Prediction Suite:** Built an evaluation harness computing lesion-grouped 95% bootstrap confidence intervals, validation-only temperature scaling (ECE/Brier/NLL reliability diagrams), selective prediction with entropy/max-softmax/MC Dropout risk-coverage curves, subgroup slice audits (explicitly omitting unverified skin-tone fairness claims), corruption stress tests (blur, brightness, color, JPEG), and Grad-CAM TP/TN/FP/FN shortcut audits. *(Real clinical metrics: `[PENDING REAL HAM10000 RUN]` — see `artifacts/reports/EVALUATION_REPORT.md`.)*
3. **Training-Serving Parity & Deployment:** Eliminated training-serving skew via a shared NumPy/Pillow preprocessing module verified by exact numerical parity tests; implemented ONNX FP32 export with PyTorch parity verification (`max_abs_diff = 1.91e-06` on CPU smoke model; p50 latency reduced from `0.63 ms` to `0.15 ms`), INT8 dynamic quantization (`0.094 MB → 0.032 MB`, 3× smaller at matching `0.5292` synthetic balanced accuracy, noting slower CPU p95), a stateless FastAPI inference service (strict MIME/size validation, zero upload persistence), and a Streamlit UI displaying top-3 calibrated probabilities, Grad-CAM overlays, referral flags, and research disclaimers.

---

## Ten Interview Questions & Answers

### 1. Why did you split by `lesion_id` with `StratifiedGroupKFold` instead of a random image-level split?
Multiple dermoscopic images can depict the exact same physical lesion (different angles, lighting, or follow-ups). A random image-level split leaks near-duplicate lesions across train and validation, inflating validation balanced accuracy. `StratifiedGroupKFold` preserves class proportions while guaranteeing zero `lesion_id` overlap across folds and between dev and held-out test.

### 2. Why are `dx_type`, `lesion_id`, and `image_id` forbidden as input features?
`lesion_id` and `image_id` are identifiers that cause memorization and spurious correlation with acquisition order. `dx_type` (e.g., histopathology vs follow-up) encodes *post-hoc diagnostic confirmation workflow*—suspicious lesions like melanoma are far more likely to be biopsied (`histo`), leaking the label and being unavailable at real triage time.

### 3. Why optimize for balanced accuracy instead of raw accuracy or weighted F1?
Dermoscopy datasets like HAM10000 are heavily imbalanced (benign nevi dominate). A naive classifier predicting mostly `nv` achieves high raw accuracy while missing dangerous melanomas. Balanced accuracy averages recall equally across all 7 classes, and we additionally report melanoma sensitivity/specificity and macro AUROC.

### 4. Why run temperature scaling and threshold selection on validation folds only?
Fitting calibration temperature `T` or referral thresholds on the held-out test set leaks test information and biases reliability and sensitivity estimates. Fitting strictly on out-of-fold validation logits keeps the single held-out test run an honest estimate of generalization.

### 5. What is the difference between predictive entropy, max-softmax, and MC Dropout for selective prediction?
Max-softmax looks only at peak confidence `1 - max(p)`. Predictive entropy `-sum(p log p)` captures full distribution spread across competing classes. MC Dropout keeps dropout active at inference across multiple stochastic forward passes (keeping BatchNorm/LayerNorm in eval mode!) to capture epistemic uncertainty arising from model weights.

### 6. Why did you gate ensembling on a paired lesion-grouped bootstrap CI?
Ensembles increase serving latency, memory, and complexity. On correlated multi-image lesions, an apparent +0.005 gain can easily be sampling noise. We compute the 95% bootstrap CI of `Δ balanced_accuracy` by resampling whole lesions and keep the ensemble only when the CI lower bound exceeds 0.

### 7. Why omit skin-tone fairness claims in your slice analysis?
Reliable Fitzpatrick / skin-tone ground-truth labels are missing in HAM10000 (and synthetic proxies). Automated image-color heuristics confuse lighting, erythema, and pigmentation. Making fairness claims on unverified proxies is scientifically unsound and potentially harmful, so we explicitly mark `skin_tone_fairness_claim = "NOT_MADE"`.

### 8. What risks did you identify for the PanDerm foundation model probe?
Two key risks: (1) **Licensing**—PanDerm and associated Derm1M/DermFM checkpoints use restrictive non-commercial licenses (`CC-BY-NC-4.0` / `CC-BY-NC-ND-4.0`), prohibiting commercial/clinical deployment; (2) **Data overlap**—public community issue `SiyuanYan1/PanDerm#17` raises potential overlap between base pretraining corpora and HAM10000/DermaMNIST, which can optimistically bias frozen-feature linear-probe scores unless independently audited.

### 9. How do you prevent training-serving skew between PyTorch training and FastAPI/ONNX serving?
Training evaluation, held-out testing, ONNX parity verification, FastAPI `/predict`, and Streamlit UI all import the exact same `preprocess_image_np` and `TabularPreprocessor` functions from `src/dermoscopy/data/preprocessing.py`. Unit tests assert exact numerical parity (`atol=0.0`) and serialization round-trip equivalence, and `test_onnx_parity.py` asserts PyTorch-vs-ONNX logit parity.

### 10. How did you handle privacy and safety in the FastAPI inference service?
Every endpoint embeds the explicit research-only / not-a-medical-device disclaimer. Uploads are validated by MIME type and byte size cap, decoded strictly in memory (`io.BytesIO`), never written to disk (verified by an automated pytest check comparing the filesystem before and after `/predict`), and discarded immediately after inference.
