# Dermoscopy MLOps Research Pipeline

> **DISCLAIMER: RESEARCH PROJECT ONLY — NOT A MEDICAL DEVICE.**
> Outputs from this repository, API, and UI are strictly for academic research and software benchmarking. Do **not** use them for clinical diagnosis, treatment, or patient triage.

Reproducible, modular PyTorch MLOps pipeline for multi-class dermoscopy skin lesion classification (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`), designed around strict leakage prevention, reliability evaluation, calibration, selective prediction, ONNX export, and stateless deployment.

---

## Architecture

```mermaid
flowchart LR
    A["Raw HAM10000 / External OR Deterministic Synthetic Data"] --> B["audit (SHA-256 manifest)"]
    B --> C["split (StratifiedGroupKFold on lesion_id)"]
    C --> D["leakage (naive vs grouped, dev only)"]
    C --> E["ablate (2-fold screen, 5-fold confirm, PanDerm audit, ensemble gate)"]
    E --> F["train (CV + val-only Temp Scaling & Referral Threshold)"]
    F --> G["evaluate (single held-out test, CIs, slices, robustness, external, Grad-CAM)"]
    F --> H["export (ONNX FP32 parity, INT8 quant, p50/p95 latency)"]
    G --> I["report (plots + EVALUATION_REPORT.md)"]
    H --> I
    F --> J["FastAPI (/predict, /health) & Streamlit UI (shared preprocessing)"]
```

## Quick Start

### 1. Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision  # or CUDA wheel
pip install -e ".[dev,ui]"
```

### 2. One-Command End-to-End Run (Synthetic Benchmark)
```bash
python -m dermoscopy.cli all --config configs/smoke.yaml
```
This runs: `synthetic` → `audit` → `split` → `leakage` → `ablate` → `train` → `evaluate` → `export` → `report`.

### 3. Run on Real HAM10000 Data
Place the official Harvard Dataverse files (`doi:10.7910/DVN/DBW86T`) at:
- `data/raw/ham10000/HAM10000_metadata.csv`
- `data/raw/ham10000/images/*.jpg`

Optional external validation dataset (evaluated with zero retraining):
- `data/raw/external/metadata.csv`
- `data/raw/external/images/*.jpg`

Then run:
```bash
python -m dermoscopy.cli all --config configs/ham10000.yaml
```

### 4. Serve API & Demo UI
```bash
# FastAPI (uploads processed in memory only; never saved to disk)
uvicorn dermoscopy.deployment.api:app --host 127.0.0.1 --port 8000

# Streamlit UI (top-3 calibrated probabilities, Grad-CAM, referral flag, disclaimer)
streamlit run src/dermoscopy/deployment/ui.py
```

### 5. Lint, Type Check, and Test
```bash
ruff check src tests
mypy src
pytest
```

---

## Documentation
- [Model Card](docs/MODEL_CARD.md) — architecture, PanDerm license (`CC-BY-NC`) & HAM10000 overlap check (`SiyuanYan1/PanDerm#17`), limitations.
- [Data Card](docs/DATA_CARD.md) — HAM10000 schema, synthetic benchmark properties, missing skin-tone label caveat.
- [Monitoring Plan](docs/MONITORING_PLAN.md) — input drift, confidence/calibration drift, referral rate monitoring.
- [Interview Guide & Resume Bullets](docs/INTERVIEW_GUIDE.md) — grounded engineering bullets + 10 interview Q&As.

## Docker Note
A multi-stage/non-root `Dockerfile` is included, **but Docker was not installed in the build environment, so the Docker image is untested locally.**

## Verified Results & Artifacts (`[SYNTHETIC BENCHMARK]`, `configs/smoke.yaml`)

> **Important:** The numbers below were produced by running `python -m dermoscopy.cli all --config configs/smoke.yaml` on the built-in **deterministic synthetic benchmark** (263 dev images / 105 lesions; 86 external images / 35 lesions; CPU PyTorch `2.16.0+cpu`, `tiny_cnn`, 2 epochs). They validate pipeline correctness, **not** clinical accuracy on real HAM10000 data.

- **Held-out test (`n=53`, 21 lesions, 95% lesion-grouped bootstrap CIs):**
  - Balanced accuracy: `0.5292` (95% CI `[0.4353, 0.7346]`)
  - Macro F1: `0.4856` (95% CI `[0.3673, 0.7332]`)
  - Macro AUROC: `0.8239` (95% CI `[0.7596, 0.8800]`)
  - Melanoma sensitivity: `1.0000` (95% CI `[1.0000, 1.0000]`) | specificity: `0.7674` (95% CI `[0.6471, 0.8658]`)
- **Calibration (OOF-fitted temperature `T = 0.406`):** ECE `0.3027 -> 0.1978` | Brier `0.6989 -> 0.6150` | NLL `1.5318 -> 1.3306`
- **Leakage experiment (dev only, seeds 42 & 43):** mean overlapping lesions in naive val = `33.0`; mean naive balanced accuracy = `0.3357` vs grouped = `0.4122` (gap `-0.0765 ± 0.0399` — noisy under 2 epochs/small sample; rerun on real HAM10000 with 5 seeds)
- **Ablation screening (2 folds) → winner `tiny_cnn_weighted_aug`:** `tiny_cnn_ce` (`0.3291`), `tiny_cnn_weighted_aug` (`0.4946`), `tiny_cnn_multimodal` (`0.3832`); ensemble gate **rejected** (`Δ=-0.0524`, 95% CI `[-0.1059, +0.0178]`)
- **External validation (zero retraining):** balanced accuracy `0.4877`, macro F1 `0.4235`, melanoma sensitivity `1.0000`
- **ONNX export & INT8 trade-off (CPU):**
  - PyTorch (`0.100 MB`): p50 `0.63 ms`, p95 `0.80 ms`
  - ONNX FP32 (`0.094 MB`): p50 `0.15 ms`, p95 `0.23 ms`, parity `max_abs_diff = 1.91e-06` (`PASS`), test balanced accuracy `0.5292`
  - ONNX INT8 dynamic (`0.032 MB`): p50 `1.49 ms`, p95 `19.29 ms` (3× smaller, same accuracy `0.5292`, slower p95 on CPU dynamic quant kernels), test balanced accuracy `0.5292`
- **Generated plots (under `artifacts/reports/`):** `confusion_matrix.png`, `reliability_diagram.png`, `selective_prediction.png`, `gradcam_gallery.png`, and `EVALUATION_REPORT.md`
- **Checks passing:** `ruff check src tests`, `mypy src` (0 issues in 35 source files), `pytest` (19/19 passed)

## Limitations
- **Real HAM10000 results pending:** Raw patient data is not bundled in this repository; synthetic smoke runs validate pipeline correctness only and are never clinical performance claims.
- **No skin-tone fairness claims:** Reliable skin-tone / Fitzpatrick annotations are absent.
- **PanDerm weights not bundled:** Gated under `CC-BY-NC` non-commercial academic license; potential HAM10000 pretraining overlap flagged in `SiyuanYan1/PanDerm#17`.
- **Forbidden features enforced:** `dx_type`, `lesion_id`, and `image_id` are strictly blocked from model inputs.
