"""Regenerate confusion matrix, reliability, selective prediction, and Markdown report."""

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


def _plot_confusion_matrix(cm: list[list[int]], classes: list[str], out_path: Path, title: str) -> Path:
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
            ax.text(j, i, str(int(arr[i, j])), ha="center", va="center", color="black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def generate_report(config: AppConfig) -> dict[str, Any]:
    """Regenerate plots and EVALUATION_REPORT.md strictly from saved prediction/eval JSONs."""
    artifacts_dir = Path(config.deployment.artifacts_dir)
    report_dir = Path(config.deployment.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    eval_path = artifacts_dir / "evaluation_results.json"
    if not eval_path.exists():
        raise FileNotFoundError(f"Evaluation results not found: {eval_path}. Run 'evaluate' first.")
    eval_data = read_json(eval_path)
    tag = "[SYNTHETIC BENCHMARK]" if eval_data.get("is_synthetic", True) else "[REAL DATA]"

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
            f"| `{metric_name}` | {vals['point']:.4f} | {vals['ci_low']:.4f} | {vals['ci_high']:.4f} |"
        )

    cal = eval_data["calibration"]
    lines.extend(
        [
            "",
            f"## Calibration (Temperature T = {cal['temperature']:.3f})",
            "",
            "| Stage | ECE | Brier | NLL |",
            "|---|---:|---:|---:|",
            f"| Before | {cal['before']['ece']:.4f} | {cal['before']['brier']:.4f} | {cal['before']['nll']:.4f} |",
            f"| After | {cal['after']['ece']:.4f} | {cal['after']['brier']:.4f} | {cal['after']['nll']:.4f} |",
        ]
    )

    leakage_path = artifacts_dir / "leakage_results.json"
    if leakage_path.exists():
        leak = read_json(leakage_path)
        lines.extend(
            [
                "",
                "## Leakage Experiment (Dev Only)",
                "",
                f"- Mean naive image-level balanced accuracy: `{leak['mean_naive_balanced_accuracy']:.4f}`",
                f"- Mean grouped balanced accuracy: `{leak['mean_grouped_balanced_accuracy']:.4f}`",
                f"- Mean leakage gap (naive - grouped): `{leak['mean_leakage_gap']:+.4f}` ± `{leak['std_leakage_gap']:.4f}`",
                f"- Mean overlapping lesions in naive val: `{leak['mean_overlap_lesions']:.1f}`",
            ]
        )

    ablation_path = artifacts_dir / "ablation_results.json"
    if ablation_path.exists():
        abl = read_json(ablation_path)
        lines.extend(
            [
                "",
                "## Ablation Table (Generated from Logs)",
                "",
                "| Experiment | Model | Loss | Aug | Multimodal | Folds | Mean Bal Acc |",
                "|---|---|---|---|---|---:|---:|",
            ]
        )
        for row in abl["screening"]:
            lines.append(
                f"| `{row['name']}` | `{row['model_name']}` | `{row['loss_name']}` | "
                f"{row['use_augmentation']} | {row['use_multimodal']} | {row['n_folds']} | "
                f"{row['mean_balanced_accuracy']:.4f} |"
            )
        if abl.get("ensemble_check"):
            ec = abl["ensemble_check"]
            lines.append(
                f"\n- **Ensemble gate:** keep=`{ec['keep_ensemble']}` | Δ={ec['delta_balanced_accuracy']:+.4f} "
                f"(95% CI [{ec['delta_ci_95_low']:+.4f}, {ec['delta_ci_95_high']:+.4f}]) — {ec['decision_reason']}"
            )
        if abl.get("panderm_probe"):
            pd_info = abl["panderm_probe"]
            lines.append(
                f"- **PanDerm probe:** status=`{pd_info['status']}` | license=`{pd_info['license']}` | "
                f"overlap=`{pd_info['overlap_status']}`"
            )

    ext = eval_data.get("external_validation")
    if ext:
        lines.extend(
            [
                "",
                "## External Validation (No Retraining)",
                "",
                f"- Balanced accuracy: `{ext['balanced_accuracy']:.4f}`",
                f"- Macro F1: `{ext['macro_f1']:.4f}`",
                f"- Melanoma sensitivity: `{ext['melanoma_sensitivity']:.4f}`",
            ]
        )

    rob = eval_data.get("robustness", {})
    if rob:
        lines.extend(
            [
                "",
                "## Robustness Stress Tests",
                "",
                "| Corruption | Balanced Acc | Macro F1 | Melanoma Sens |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, m in rob.items():
            lines.append(
                f"| `{name}` | {m['balanced_accuracy']:.4f} | {m['macro_f1']:.4f} | {m['melanoma_sensitivity']:.4f} |"
            )

    export_path = artifacts_dir / "export_report.json"
    if export_path.exists():
        exp = read_json(export_path)
        lines.extend(
            [
                "",
                "## Export & Quantization Trade-off",
                "",
                f"- PyTorch CPU latency: p50=`{exp['pytorch_cpu_latency']['p50_ms']:.2f} ms`, p95=`{exp['pytorch_cpu_latency']['p95_ms']:.2f} ms`",
                f"- PyTorch checkpoint size: `{exp['pytorch_size_mb']:.2f} MB`",
                f"- ONNX exported: `{exp['onnx_exported']}` | parity passed: `{exp.get('parity_passed')}` | max abs diff: `{exp.get('parity_max_abs_diff')}`",
                f"- INT8 quantized: `{exp['int8_quantized']}` | size: `{exp.get('onnx_int8_size_mb')}` MB",
            ]
        )

    lines.extend(
        [
            "",
            "## Generated Figures",
            "",
            f"- Confusion matrix: `{cm_path.name}`",
            f"- Reliability diagram: `{rel_path.name}`",
            f"- Selective prediction: `{sel_path.name}`",
            "- Grad-CAM gallery: `gradcam_gallery.png`",
        ]
    )

    md_path = report_dir / "EVALUATION_REPORT.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Report written to %s", md_path)
    return {
        "report_md": str(md_path),
        "confusion_matrix_png": str(cm_path),
        "reliability_diagram_png": str(rel_path),
        "selective_prediction_png": str(sel_path),
    }
