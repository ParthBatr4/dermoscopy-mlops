"""ONNX export, PyTorch numerical parity check, INT8 quantization, and trade-off report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score

from dermoscopy.config import AppConfig
from dermoscopy.data.preprocessing import TabularPreprocessor, preprocess_image_np
from dermoscopy.deployment.benchmark import benchmark_callable
from dermoscopy.logging_utils import get_logger, read_json, write_json
from dermoscopy.models.multimodal import build_model

logger = get_logger(__name__)


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Restore model and checkpoint metadata safely."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(
        model_name=ckpt["model_name"],
        num_classes=int(ckpt["num_classes"]),
        use_multimodal=bool(ckpt["use_multimodal"]),
        tabular_dim=int(ckpt["tabular_dim"]),
        dropout=float(ckpt["dropout"]),
        pretrained=False,
        image_size=int(ckpt["image_size"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def export_and_benchmark_onnx(config: AppConfig) -> dict[str, Any]:
    """Export final model to ONNX, verify PyTorch parity, quantize INT8, and benchmark."""
    artifacts_dir = Path(config.deployment.artifacts_dir)
    model_dir = Path(config.deployment.model_dir)
    ckpt_path = model_dir / "best_fold0.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}. Run 'train' first.")

    cpu = torch.device("cpu")
    model_cpu, ckpt = load_checkpoint_model(ckpt_path, cpu)
    image_size = int(ckpt["image_size"])
    use_multimodal = bool(ckpt["use_multimodal"])
    tabular_dim = int(ckpt["tabular_dim"])
    classes = list(ckpt["classes"])
    class_to_idx = {c: i for i, c in enumerate(classes)}

    calib_meta_path = model_dir / "calibration_and_referral.json"
    temperature = (
        float(read_json(calib_meta_path).get("temperature", 1.0)) if calib_meta_path.exists() else 1.0
    )

    dummy_img = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)
    dummy_tab = torch.zeros(1, tabular_dim, dtype=torch.float32)

    onnx_fp32_path = model_dir / "model_fp32.onnx"
    onnx_int8_path = model_dir / "model_int8.onnx"

    if use_multimodal:
        inputs: tuple[Any, ...] = (dummy_img, dummy_tab)
        input_names = ["image", "tabular"]
        dynamic_axes: dict[str, dict[int, str]] = {
            "image": {0: "batch"},
            "tabular": {0: "batch"},
            "logits": {0: "batch"},
        }
    else:
        inputs = (dummy_img,)
        input_names = ["image"]
        dynamic_axes = {"image": {0: "batch"}, "logits": {0: "batch"}}

    export_report: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "model_name": ckpt["model_name"],
        "use_multimodal": use_multimodal,
        "image_size": image_size,
        "temperature": temperature,
        "onnx_exported": False,
        "int8_quantized": False,
        "pytorch_cpu_latency": benchmark_callable(
            lambda: model_cpu(dummy_img, dummy_tab if use_multimodal else None),
            warmup=config.deployment.benchmark_warmup,
            iters=config.deployment.benchmark_iters,
        ),
    }

    if torch.cuda.is_available():
        gpu = torch.device("cuda")
        model_gpu, _ = load_checkpoint_model(ckpt_path, gpu)
        g_img = dummy_img.to(gpu)
        g_tab = dummy_tab.to(gpu) if use_multimodal else None

        def _gpu_step() -> None:
            with torch.no_grad():
                _ = model_gpu(g_img, g_tab)
            torch.cuda.synchronize()

        export_report["pytorch_gpu_latency"] = benchmark_callable(
            _gpu_step,
            warmup=config.deployment.benchmark_warmup,
            iters=config.deployment.benchmark_iters,
        )
    else:
        export_report["pytorch_gpu_latency"] = None

    export_report["pytorch_size_mb"] = float(ckpt_path.stat().st_size / (1024 * 1024))

    try:
        import onnxruntime as ort
        from onnxruntime.quantization import QuantType, quantize_dynamic

        with torch.no_grad():
            torch.onnx.export(
                model_cpu,
                inputs,
                str(onnx_fp32_path),
                input_names=input_names,
                output_names=["logits"],
                dynamic_axes=dynamic_axes,
                opset_version=config.deployment.onnx_opset,
                do_constant_folding=True,
                dynamo=False,
            )
        export_report["onnx_exported"] = True
        export_report["onnx_fp32_path"] = str(onnx_fp32_path)
        export_report["onnx_fp32_size_mb"] = float(onnx_fp32_path.stat().st_size / (1024 * 1024))

        sess_fp32 = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
        ort_inputs = (
            {"image": dummy_img.numpy(), "tabular": dummy_tab.numpy()}
            if use_multimodal
            else {"image": dummy_img.numpy()}
        )
        with torch.no_grad():
            pt_out = model_cpu(dummy_img, dummy_tab if use_multimodal else None).numpy()
        onnx_out = sess_fp32.run(None, ort_inputs)[0]
        max_abs_diff = float(np.max(np.abs(pt_out - onnx_out)))
        export_report["parity_max_abs_diff"] = max_abs_diff
        export_report["parity_atol"] = config.deployment.onnx_parity_atol
        export_report["parity_passed"] = bool(max_abs_diff <= config.deployment.onnx_parity_atol)
        export_report["onnx_fp32_cpu_latency"] = benchmark_callable(
            lambda: sess_fp32.run(None, ort_inputs),
            warmup=config.deployment.benchmark_warmup,
            iters=config.deployment.benchmark_iters,
        )

        # INT8 dynamic quantization trade-off.
        quantize_dynamic(
            model_input=str(onnx_fp32_path),
            model_output=str(onnx_int8_path),
            weight_type=QuantType.QInt8,
        )
        export_report["int8_quantized"] = True
        export_report["onnx_int8_path"] = str(onnx_int8_path)
        export_report["onnx_int8_size_mb"] = float(onnx_int8_path.stat().st_size / (1024 * 1024))

        sess_int8 = ort.InferenceSession(str(onnx_int8_path), providers=["CPUExecutionProvider"])
        int8_out = sess_int8.run(None, ort_inputs)[0]
        export_report["int8_max_abs_diff_vs_fp32"] = float(np.max(np.abs(onnx_out - int8_out)))
        export_report["onnx_int8_cpu_latency"] = benchmark_callable(
            lambda: sess_int8.run(None, ort_inputs),
            warmup=config.deployment.benchmark_warmup,
            iters=config.deployment.benchmark_iters,
        )

        # Accuracy comparison on saved held-out test split.
        splits_csv = Path(config.data.manifests_dir) / "splits.csv"
        if splits_csv.exists():
            test_df = pd.read_csv(splits_csv)
            test_df = test_df.loc[test_df["partition"] == "test"].reset_index(drop=True)
            if not test_df.empty:
                tab_prep = (
                    TabularPreprocessor.from_dict(ckpt["tabular_preprocessor"])
                    if ckpt.get("tabular_preprocessor")
                    else None
                )
                imgs = []
                for p in test_df["image_path"]:
                    with Image.open(Path(str(p))) as im:
                        imgs.append(
                            preprocess_image_np(
                                im,
                                image_size=image_size,
                                mean=config.preprocessing.mean,
                                std=config.preprocessing.std,
                            )
                        )
                x_batch = np.stack(imgs, axis=0)
                t_batch = (
                    tab_prep.transform(test_df)
                    if (use_multimodal and tab_prep is not None)
                    else np.zeros((len(test_df), tabular_dim), dtype=np.float32)
                )
                y_true = np.array([class_to_idx[str(dx)] for dx in test_df["dx"]], dtype=int)
                feed = {"image": x_batch, "tabular": t_batch} if use_multimodal else {"image": x_batch}
                fp32_probs = softmax(sess_fp32.run(None, feed)[0] / max(temperature, 1e-6), axis=1)
                int8_probs = softmax(sess_int8.run(None, feed)[0] / max(temperature, 1e-6), axis=1)
                export_report["fp32_test_balanced_accuracy"] = float(
                    balanced_accuracy_score(y_true, fp32_probs.argmax(axis=1))
                )
                export_report["int8_test_balanced_accuracy"] = float(
                    balanced_accuracy_score(y_true, int8_probs.argmax(axis=1))
                )
    except Exception as exc:
        export_report["onnx_error"] = str(exc)
        logger.warning("ONNX export/quantization incomplete: %s", exc)

    out_path = artifacts_dir / "export_report.json"
    write_json(out_path, export_report)
    logger.info(
        "Export complete: onnx=%s parity=%s int8=%s",
        export_report["onnx_exported"],
        export_report.get("parity_passed"),
        export_report["int8_quantized"],
    )
    return export_report
