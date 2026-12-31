# Dermoscopy MLOps Research Pipeline

> **DISCLAIMER: RESEARCH PROJECT ONLY — NOT A MEDICAL DEVICE.**
>
> This repository is intended exclusively for academic research, experimentation, and software benchmarking. Its predictions must not be used for clinical diagnosis, treatment decisions, or patient triage.

A reproducible, modular PyTorch MLOps pipeline for seven-class dermoscopic skin-lesion image classification. The project focuses on data leakage prevention, lesion-level splitting, model evaluation, probability calibration, robustness testing, explainability, ONNX deployment, and inference benchmarking.

**Primary dataset:** HAM10000
**Primary model:** ResNet18
**Task:** Seven-class image classification

Classes: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`.

---

## 1. Project Architecture

```mermaid
flowchart TD
    A["HAM10000 / External Dataset / Synthetic Benchmark"]
    A --> B["Data Audit and SHA-256 Manifest"]
    B --> C["Stratified Group Splitting by Lesion ID"]
    C --> D["Leakage Analysis"]
    C --> E["Model Ablation and Selection"]
    E --> F["Cross-Validation and Training"]
    F --> G["Validation-Only Calibration"]
    G --> H["Held-Out Test Evaluation"]
    H --> I["Confidence Intervals and Robustness"]
    H --> J["Grad-CAM and Explainability"]
    G --> K["ONNX FP32 Export and INT8 Quantization"]
    I --> L["Evaluation Report and Figures"]
    J --> L
    K --> L
    G --> M["FastAPI and Streamlit Deployment"]
```

### Main engineering components

- **Data auditing:** Dataset validation, image-path resolution, metadata checks, and SHA-256 manifests.
- **Leakage prevention:** Lesion-level grouped splitting to prevent images belonging to the same lesion from appearing across different partitions.
- **Model experimentation:** Configurable model architectures, loss functions, augmentation, and ablation experiments.
- **Training:** PyTorch-based training and cross-validation.
- **Calibration:** Temperature scaling using validation data.
- **Evaluation:** Held-out testing, classification metrics, lesion-grouped bootstrap confidence intervals, and robustness experiments.
- **Explainability:** Grad-CAM visualizations.
- **Deployment:** ONNX FP32 export, INT8 quantization, FastAPI, and Streamlit.
- **Reporting:** Generated evaluation reports, reliability diagrams, confusion matrices, and other figures.

---

## 2. Repository Structure

```text
dermoscopy-mlops/
│
├── configs/
│   ├── base.yaml
│   ├── ham10000.yaml
│   └── smoke.yaml
│
├── data/
│   ├── raw/
│   ├── synthetic/
│   └── manifests/
│
├── docs/
│   ├── DATA_CARD.md
│   ├── MODEL_CARD.md
│   ├── MONITORING_PLAN.md
│   └── INTERVIEW_GUIDE.md
│
├── src/
│   └── dermoscopy/
│       ├── data/
│       ├── models/
│       ├── training/
│       ├── evaluation/
│       ├── deployment/
│       └── reporting/
│
├── tests/
├── artifacts/
├── Dockerfile
├── pyproject.toml
└── README.md
```

Generated datasets, model checkpoints, and experiment artifacts are not bundled in the repository.

---

## 3. Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd dermoscopy-mlops
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install PyTorch (CPU example):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

For GPU acceleration, install the appropriate PyTorch build for your CUDA environment.

Install the project and development dependencies:

```bash
pip install -e ".[dev,ui]"
```

---

## 4. Running the Pipeline

### A. Synthetic pipeline benchmark

The repository includes a deterministic synthetic dataset generator for testing pipeline functionality without downloading HAM10000.

```bash
python -m dermoscopy.cli all --config configs/smoke.yaml
```

The end-to-end command executes the configured pipeline stages:

`synthetic → audit → split → leakage → ablate → train → evaluate → export → report`

Synthetic benchmark results must not be interpreted as real-world medical performance.

### B. Real HAM10000 dataset

The real-data experiment uses the HAM10000 dataset.

Dataset source:

[HAM10000 — Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T)

Download the dataset and arrange the files as follows:

```text
data/
└── raw/
    └── ham10000/
        ├── HAM10000_metadata.csv
        └── images/
            ├── ISIC_0024306.jpg
            ├── ISIC_0024307.jpg
            └── ...
```

The repository does not distribute the dataset.

Optional external validation data can be placed under:

```text
data/
└── raw/
    └── external/
        ├── metadata.csv
        └── images/
```

The external dataset must follow the metadata and image-ID schema expected by the pipeline.

Run the real-data experiment:

```bash
python -m dermoscopy.cli all --config configs/ham10000.yaml
```

**Important:** The public configuration assumes the dataset is stored under `data/raw/ham10000`. If your dataset is stored elsewhere, edit the `metadata_csv` and `image_dir` fields in your local configuration.

Do not commit machine-specific dataset paths.

---

## 5. Real HAM10000 Evaluation Results

The following results were obtained from the real HAM10000 experiment using ResNet18.

### Held-out test performance

Test set: 2,004 images. Confidence intervals use lesion-grouped bootstrap evaluation at 95%.

| Metric | Result | 95% Confidence Interval |
|---|---:|---:|
| Balanced Accuracy | **0.6682** | 0.6202–0.7206 |
| Macro F1 | **0.5771** | 0.5305–0.6178 |
| Macro AUROC | **0.9386** | 0.9263–0.9506 |
| Melanoma Sensitivity | **0.5856** | 0.5102–0.6667 |
| Melanoma Specificity | **0.9052** | 0.8880–0.9213 |

### Per-class performance

The current evaluation report provides aggregate metrics and melanoma-specific sensitivity and specificity. Per-class F1 scores and individual class sample counts are not included in the published evaluation report, so they are intentionally omitted here.

### Probability calibration

Temperature scaling was applied using validation data.

| Metric | Before | After |
|---|---:|---:|
| Expected Calibration Error | 0.0589 | **0.0222** |
| Brier Score | 0.3590 | **0.3520** |
| Negative Log-Likelihood | 0.6983 | **0.6685** |

Learned temperature: `1.3701`.

These results indicate improved probability calibration on the evaluated data; they do not establish clinical reliability.

---

## 6. Leakage and Robustness Analysis

### Leakage experiment

A development-only comparison was performed between naive image-level splitting and lesion-grouped splitting.

| Measurement | Result |
|---|---:|
| Mean naive validation balanced accuracy | 0.7580 |
| Mean grouped validation balanced accuracy | 0.7263 |
| Mean difference | +0.0317 |
| Standard deviation of difference | 0.0287 |
| Mean overlapping lesions in naive validation | 575.4 |

This experiment illustrates why lesion-level grouping matters: multiple images of the same lesion can otherwise cross dataset partitions and make evaluation less representative.

These are development-only results, not held-out test metrics.

### Robustness experiments

The model was evaluated under image perturbations, including blur, brightness changes, color changes, and JPEG compression.

| Condition | Balanced Accuracy | Macro F1 |
|---|---:|---:|
| Clean | 0.6683 | 0.5773 |
| Gaussian blur | 0.6376 | 0.5500 |
| Brightness 0.65× | 0.4624 | 0.4564 |
| Brightness 1.35× | 0.5867 | 0.4505 |
| Color 0.5× | 0.5778 | 0.4368 |
| Color 1.5× | 0.6405 | 0.5646 |
| JPEG quality 25 | 0.6480 | 0.5588 |
| JPEG quality 10 | 0.5126 | 0.4302 |

These are experimental stress tests. They demonstrate sensitivity to certain image transformations and should not be interpreted as a complete assessment of real-world distribution shifts.

---

## 7. Model Export and Inference Benchmarking

The trained ResNet18 model was exported to ONNX FP32 and dynamically quantized to INT8.

### Model size and inference latency

| Runtime / Format | Device | Model Size | P50 Latency | P95 Latency |
|---|---|---:|---:|---:|
| PyTorch FP32 | CPU | 42.72 MB | 22.75 ms | 28.12 ms |
| PyTorch FP32 | GPU | 42.72 MB | 3.04 ms | 6.31 ms |
| ONNX FP32 | CPU | 42.64 MB | 8.10 ms | 8.97 ms |
| ONNX INT8 | CPU | 10.72 MB | 145.06 ms | 160.20 ms |

### Export validation

- ONNX FP32 export: Passed.
- FP32 numerical parity: Passed.
- Maximum absolute difference: `7.15e-07`.
- INT8 quantization: Completed.
- INT8 inference: Passed.
- INT8 test evaluation: Completed on 2,004 samples.

### INT8 accuracy comparison

| Metric | Result |
|---|---:|
| ONNX FP32 balanced accuracy | 0.6682 |
| ONNX INT8 balanced accuracy | 0.6686 |
| Model size reduction | Approximately 74.9% |

**Important performance observation:** INT8 reduced model size considerably but was slower than FP32 ONNX inference on the tested CPU. Quantization does not guarantee faster inference; performance depends on the hardware and runtime implementation.

Latency measurements are environment-dependent and should not be treated as universal benchmarks. CPU and GPU results are measured on different execution devices and should be interpreted accordingly.

---

## 8. Generated Reports and Visualizations

The evaluation pipeline generates the following files under `artifacts/reports/`:

- `EVALUATION_REPORT.md`
- `confusion_matrix.png`
- `reliability_diagram.png`
- `selective_prediction.png`
- `gradcam_gallery.png`

The evaluation report contains the measured metrics, confidence intervals, calibration results, leakage analysis, robustness experiments, export measurements, and limitations.

Artifacts are generated locally and are not automatically committed to Git.

---

## 9. API and Interactive Demo

### FastAPI

Start the API:

```bash
uvicorn dermoscopy.deployment.api:app --host 127.0.0.1 --port 8000
```

Health endpoint:

```text
GET /health
```

Prediction endpoint:

```text
POST /predict
```

The API supports image-based inference using the available deployment model.

### Streamlit

Start the interactive UI:

```bash
streamlit run src/dermoscopy/deployment/ui.py
```

The interface includes:

- Top-three predicted classes.
- Calibrated class probabilities.
- Grad-CAM visualization.
- Referral flag.
- Research disclaimer.

The trained deployment artifacts must be available locally before using the API or UI.

---

## 10. Development and Testing

Run Ruff:

```bash
python -m ruff check .
```

Run the test suite:

```bash
python -m pytest
```

The current project verification recorded:

- Ruff: all checks passed.
- Pytest: **22 passed**.

---

## 11. Documentation

Additional project documentation:

- [Model Card](docs/MODEL_CARD.md) — model architecture, intended use, limitations, and PanDerm-related considerations.
- [Data Card](docs/DATA_CARD.md) — dataset schema, synthetic benchmark, and data limitations.
- [Monitoring Plan](docs/MONITORING_PLAN.md) — input drift, calibration monitoring, and referral-rate monitoring.
- [Interview Guide](docs/INTERVIEW_GUIDE.md) — technical explanations and project interview preparation.

---

## 12. Synthetic Pipeline Benchmark

The project includes a deterministic synthetic-data workflow for testing the end-to-end pipeline without downloading HAM10000.

Run it using:

```bash
python -m dermoscopy.cli all --config configs/smoke.yaml
```

Synthetic benchmark outputs are intended for software and workflow validation only. They must not be interpreted as real-data model performance or evidence of medical effectiveness.

---

## 13. Limitations and Responsible Use

- **Research only:** This project is not a medical device and has not been clinically validated.
- **Class imbalance:** HAM10000 contains substantially different sample counts across lesion classes.
- **Melanoma sensitivity:** The measured held-out melanoma sensitivity is limited and does not support clinical use.
- **Skin-tone evaluation:** Reliable skin-tone or Fitzpatrick annotations are not available for making fairness claims.
- **External generalization:** Performance on other institutions, devices, populations, and acquisition conditions requires independent validation.
- **PanDerm:** Optional pretrained-model investigations require attention to the applicable `CC-BY-NC` license and potential HAM10000 pretraining overlap.
- **Forbidden features:** `dx_type`, `lesion_id`, and `image_id` must not be used as model inputs.
- **Quantization:** INT8 performance depends on the inference hardware and runtime.

All predictions and visualizations are experimental outputs and must not be used to make medical decisions.

---

## 14. License and Dataset Attribution

HAM10000 is distributed through Harvard Dataverse. Users should review and comply with the dataset's applicable terms and attribution requirements before downloading or using it.

Any third-party pretrained weights, datasets, and assets used in experiments remain subject to their respective licenses.

---

**Project scope:** Applied computer vision, machine learning engineering, reproducible experimentation, model evaluation, calibration, robustness analysis, and deployment-oriented MLOps.