
"""Regenerate evaluation plots and Markdown report from saved artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dermoscopy.config import AppConfig
from dermoscopy.evaluation.calibration import plot_reliability_diagram
from dermoscopy.evaluation.selective import plot_selective_curves
from dermoscopy.logging_utils import get_logger, read_json

logger = get_logger(__name__)


def _plot_confusion_matrix(
    cm: list[list[int]],
    classes: list[str],
    out_path: Path,
    title: str,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.asarray(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))

    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(int(arr[i, j])),
                ha="center",
                va="center",
                color="black",
                fontsize=8,
            )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

    return out_path


def generate_report(config: AppConfig) -> dict[str, Any]:
    """Regenerate plots and report from saved evaluation and deployment artifacts."""

    artifacts_dir = Path(config.deployment.artifacts_dir)
    report_dir = Path(config.deployment.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    eval_path = artifacts_dir / "evaluation_results.json"

    if not eval_path.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {eval_path}. Run 'evaluate' first."
        )

    eval_data = read_json(eval_path)

    is_synthetic = eval_data.get("is_synthetic", True)
    tag = "[SYNTHETIC BENCHMARK]" if is_synthetic else "[REAL DATA]"

    # ---------------------------------------------------------
    # Evaluation figures
    # ---------------------------------------------------------

    cm_path = _plot_confusion_matrix(
        eval_data["test_metrics"]["confusion_matrix"],
        eval_data["test_metrics"]["classes"],
        report_dir / "confusion_matrix.png",
        title=f"Held-Out Test Confusion Matrix {tag}",
    )

    rel_path = plot_reliability_diagram(
        eval_data["calibration"],
        report_dir / "reliability_diagram.png",
        title_prefix=f"Calibration Reliability {tag}",
    )

    sel_path = plot_selective_curves(
        eval_data["selective_prediction"],
        report_dir / "selective_prediction.png",
        title_prefix=f"Selective Prediction {tag}",
    )

    # ---------------------------------------------------------
    # Main evaluation report
    # ---------------------------------------------------------

    cis = eval_data["test_cis_95_grouped"]

    lines = [
        f"# Evaluation Report {tag}",
        "",
        f"> **Disclaimer:** {config.project.disclaimer}",
        "",
        "## Held-Out Test Metrics (95% Lesion-Grouped Bootstrap CIs)",
        "",
        "| Metric | Point | CI Low (2.5%) | CI High (97.5%) |",
        "|---|---:|---:|---:|",
    ]

    for metric_name, vals in cis.items():
        lines.append(
            f"| `{metric_name}` | {vals['point']:.4f} | "
            f"{vals['ci_low']:.4f} | {vals['ci_high']:.4f} |"
        )

    # ---------------------------------------------------------
    # Calibration
    # ---------------------------------------------------------

    cal = eval_data["calibration"]

    lines.extend(
        [
            "",
            f"## Calibration (Temperature T = {cal['temperature']:.3f})",
            "",
            "| Stage | ECE | Brier | NLL |",
            "|---|---:|---:|---:|",
            f"| Before | {cal['before']['ece']:.4f} | "
            f"{cal['before']['brier']:.4f} | {cal['before']['nll']:.4f} |",
            f"| After | {cal['after']['ece']:.4f} | "
            f"{cal['after']['brier']:.4f} | {cal['after']['nll']:.4f} |",
        ]
    )

    # ---------------------------------------------------------
    # Data leakage experiment
    # ---------------------------------------------------------

    leakage_path = artifacts_dir / "leakage_results.json"

    if leakage_path.exists():
        leak = read_json(leakage_path)

        lines.extend(
            [
                "",
                "## Leakage Experiment (Development Data Only)",
                "",
                f"- Mean naive image-level balanced accuracy: "
                f"`{leak['mean_naive_balanced_accuracy']:.4f}`",
                f"- Mean grouped balanced accuracy: "
                f"`{leak['mean_grouped_balanced_accuracy']:.4f}`",
                f"- Mean leakage gap (naive - grouped): "
                f"`{leak['mean_leakage_gap']:+.4f}` "
                f"+/- `{leak['std_leakage_gap']:.4f}`",
                f"- Mean overlapping lesions in naive validation: "
                f"`{leak['mean_overlap_lesions']:.1f}`",
            ]
        )

    # ---------------------------------------------------------
    # Ablation experiments
    # Exclude synthetic or unverified ablation results.
    # ---------------------------------------------------------

    ablation_path = artifacts_dir / "ablation_results.json"

    if ablation_path.exists():
        abl = read_json(ablation_path)

        if not abl.get("is_synthetic", True):
            lines.extend(
                [
                    "",
                    "## Ablation Table (Generated from Logs)",
                    "",
                    "| Experiment | Model | Loss | Augmentation | "
                    "Multimodal | Folds | Mean Balanced Accuracy |",
                    "|---|---|---|---|---|---:|---:|",
                ]
            )

            for row in abl.get("screening", []):
                lines.append(
                    f"| `{row['name']}` | `{row['model_name']}` | "
                    f"`{row['loss_name']}` | "
                    f"{row['use_augmentation']} | "
                    f"{row['use_multimodal']} | "
                    f"{row['n_folds']} | "
                    f"{row['mean_balanced_accuracy']:.4f} |"
                )

            if abl.get("ensemble_check"):
                ec = abl["ensemble_check"]

                lines.append(
                    f"\n- **Ensemble gate:** keep=`{ec['keep_ensemble']}` | "
                    f"delta=`{ec['delta_balanced_accuracy']:+.4f}` "
                    f"(95% CI "
                    f"[{ec['delta_ci_95_low']:+.4f}, "
                    f"{ec['delta_ci_95_high']:+.4f}]) - "
                    f"{ec['decision_reason']}"
                )

            if abl.get("panderm_probe"):
                pd_info = abl["panderm_probe"]

                lines.append(
                    f"- **PanDerm probe:** status=`{pd_info['status']}` | "
                    f"license=`{pd_info['license']}` | "
                    f"overlap=`{pd_info['overlap_status']}`"
                )

        else:
            logger.info(
                "Skipping synthetic or unverified ablation results "
                "in the current evaluation report."
            )

    # ---------------------------------------------------------
    # External validation
    # ---------------------------------------------------------

    ext = eval_data.get("external_validation")

    if ext:
        lines.extend(
            [
                "",
                "## External Validation (No Retraining)",
                "",
                f"- Balanced accuracy: `{ext['balanced_accuracy']:.4f}`",
                f"- Macro F1: `{ext['macro_f1']:.4f}`",
                f"- Melanoma sensitivity: "
                f"`{ext['melanoma_sensitivity']:.4f}`",
            ]
        )

    # ---------------------------------------------------------
    # Robustness experiments
    # ---------------------------------------------------------

    rob = eval_data.get("robustness", {})

    if rob:
        lines.extend(
            [
                "",
                "## Robustness Stress Tests",
                "",
                "| Corruption | Balanced Accuracy | Macro F1 | "
                "Melanoma Sensitivity |",
                "|---|---:|---:|---:|",
            ]
        )

        for name, metrics in rob.items():
            lines.append(
                f"| `{name}` | "
                f"{metrics['balanced_accuracy']:.4f} | "
                f"{metrics['macro_f1']:.4f} | "
                f"{metrics['melanoma_sensitivity']:.4f} |"
            )

    # ---------------------------------------------------------
    # Model export and quantization
    # ---------------------------------------------------------

    export_path = artifacts_dir / "export_report.json"

    if export_path.exists():
        exp = read_json(export_path)

        pytorch_cpu = exp.get("pytorch_cpu_latency", {})
        pytorch_gpu = exp.get("pytorch_gpu_latency", {})
        onnx_fp32 = exp.get("onnx_fp32_cpu_latency", {})
        onnx_int8 = exp.get("onnx_int8_cpu_latency", {})

        pytorch_size = exp.get("pytorch_size_mb")
        fp32_size = exp.get("onnx_fp32_size_mb")
        int8_size = exp.get("onnx_int8_size_mb")

        lines.extend(
            [
                "",
                "## Model Export and Quantization",
                "",
                "### Export validation",
                "",
                f"- Model architecture: `{exp.get('model_name', 'N/A')}`",
                f"- Input image size: `{exp.get('image_size', 'N/A')}`",
                f"- ONNX FP32 exported: `{exp.get('onnx_exported', False)}`",
                f"- FP32 parity passed: `{exp.get('parity_passed', False)}`",
                f"- Maximum FP32 parity difference: "
                f"`{exp.get('parity_max_abs_diff', 'N/A')}`",
                f"- INT8 quantization completed: "
                f"`{exp.get('int8_quantized', False)}`",
                f"- INT8 inference passed: "
                f"`{exp.get('int8_inference_passed', False)}`",
                f"- Complete INT8 test evaluation: "
                f"`{exp.get('int8_test_evaluated', False)}`",
                f"- Test samples evaluated during export: "
                f"`{exp.get('test_samples_evaluated', 'N/A')}`",
                f"- Test inference batch size: "
                f"`{exp.get('test_inference_batch_size', 'N/A')}`",
                "",
                "### Model size",
                "",
                "| Model | Size (MB) |",
                "|---|---:|",
                f"| PyTorch FP32 | {pytorch_size:.2f} |"
                if pytorch_size is not None
                else "| PyTorch FP32 | N/A |",
                f"| ONNX FP32 | {fp32_size:.2f} |"
                if fp32_size is not None
                else "| ONNX FP32 | N/A |",
                f"| ONNX INT8 | {int8_size:.2f} |"
                if int8_size is not None
                else "| ONNX INT8 | N/A |",
            ]
        )

        if fp32_size and int8_size:
            reduction = (1 - int8_size / fp32_size) * 100

            lines.append(
                f"\n- INT8 model size reduction relative to ONNX FP32: "
                f"`{reduction:.2f}%`"
            )

        lines.extend(
            [
                "",
                "### Inference latency",
                "",
                "| Runtime | P50 (ms) | P95 (ms) | Mean (ms) |",
                "|---|---:|---:|---:|",
            ]
        )

        for runtime_name, latency in [
            ("PyTorch CPU", pytorch_cpu),
            ("PyTorch GPU", pytorch_gpu),
            ("ONNX FP32 CPU", onnx_fp32),
            ("ONNX INT8 CPU", onnx_int8),
        ]:
            if latency:
                lines.append(
                    f"| {runtime_name} | "
                    f"{latency['p50_ms']:.2f} | "
                    f"{latency['p95_ms']:.2f} | "
                    f"{latency['mean_ms']:.2f} |"
                )

        # Test-set accuracy comparison
        fp32_accuracy = exp.get("fp32_test_balanced_accuracy")
        int8_accuracy = exp.get("int8_test_balanced_accuracy")

        if fp32_accuracy is not None and int8_accuracy is not None:
            lines.extend(
                [
                    "",
                    "### Held-Out Test Accuracy Comparison",
                    "",
                    "| Runtime | Balanced Accuracy |",
                    "|---|---:|",
                    f"| ONNX FP32 | {fp32_accuracy:.4f} |",
                    f"| ONNX INT8 | {int8_accuracy:.4f} |",
                    "",
                    f"- INT8 minus FP32 balanced accuracy: "
                    f"`{int8_accuracy - fp32_accuracy:+.4f}`",
                ]
            )

    # ---------------------------------------------------------
    # Generated figures
    # ---------------------------------------------------------

    lines.extend(
        [
            "",
            "## Generated Figures",
            "",
            f"- Confusion matrix: `{cm_path.name}`",
            f"- Reliability diagram: `{rel_path.name}`",
            f"- Selective prediction: `{sel_path.name}`",
            "- Grad-CAM gallery: `gradcam_gallery.png`",
            "",
            "## Interpretation and Limitations",
            "",
            "- Results are from the specified HAM10000 dataset split.",
            "- Validation and held-out test metrics are reported separately.",
            "- Robustness stress tests are experimental corruption tests.",
            "- Export benchmarks are hardware and runtime dependent.",
            "- INT8 quantization results do not establish clinical equivalence.",
            "- This project is for research and educational purposes only.",
            "  It is not validated for clinical diagnosis or patient triage.",
        ]
    )

    # ---------------------------------------------------------
    # Save report
    # ---------------------------------------------------------

    md_path = report_dir / "EVALUATION_REPORT.md"

    md_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    logger.info("Report written to %s", md_path)

    return {
        "report_md": str(md_path),
        "confusion_matrix_png": str(cm_path),
        "reliability_diagram_png": str(rel_path),
        "selective_prediction_png": str(sel_path),
    }
