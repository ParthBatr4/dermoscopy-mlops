"""ONNX export and numerical parity test (runs when torch + onnxruntime are installed)."""

from __future__ import annotations

from pathlib import Path

import pytest

from dermoscopy.config import AppConfig


def test_onnx_export_parity(synthetic_config: AppConfig) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    from dermoscopy.cli import run_stage
    from dermoscopy.logging_utils import read_json

    for stage in ("audit", "split", "train", "export"):
        run_stage(stage, synthetic_config)

    report = read_json(Path(synthetic_config.deployment.artifacts_dir) / "export_report.json")
    assert report["onnx_exported"] is True
    assert report["parity_passed"] is True
    assert report["int8_quantized"] is True
