"""FastAPI inference service with strict validation, zero upload persistence, and disclaimer."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from scipy.special import softmax

from dermoscopy.constants import (
    ALLOWED_MIME_TYPES,
    HAM10000_CLASSES,
    MAX_UPLOAD_BYTES_DEFAULT,
    RESEARCH_DISCLAIMER,
)
from dermoscopy.data.preprocessing import TabularPreprocessor, preprocess_image_np
from dermoscopy.evaluation.selective import predictive_entropy
from dermoscopy.logging_utils import read_json


class ClassProbability(BaseModel):
    label: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    top_predictions: list[ClassProbability]
    entropy: float = Field(ge=0.0)
    referral_recommended: bool
    referral_threshold: float
    temperature: float
    model_name: str
    is_synthetic_model: bool
    disclaimer: str = RESEARCH_DISCLAIMER


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    disclaimer: str = RESEARCH_DISCLAIMER


class InferenceBundle:
    """In-memory model + preprocessing + calibration bundle."""

    def __init__(self) -> None:
        self.model: Any = None
        self.model_name: str = "unloaded"
        self.classes: list[str] = list(HAM10000_CLASSES)
        self.image_size: int = 64
        self.use_multimodal: bool = False
        self.tabular_dim: int = 1
        self.tabular_preprocessor: TabularPreprocessor | None = None
        self.temperature: float = 1.0
        self.referral_threshold: float = 1.0
        self.is_synthetic_model: bool = True
        self.mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
        self.std: tuple[float, float, float] = (0.229, 0.224, 0.225)
        self.max_upload_bytes: int = MAX_UPLOAD_BYTES_DEFAULT
        self.allowed_mime_types: frozenset[str] = ALLOWED_MIME_TYPES

    def load_from_dir(self, model_dir: Path) -> bool:
        ckpt_path = model_dir / "best_fold0.pt"
        if not ckpt_path.exists():
            return False
        import torch

        from dermoscopy.deployment.export_onnx import load_checkpoint_model

        model, ckpt = load_checkpoint_model(ckpt_path, torch.device("cpu"))
        self.model = model
        self.model_name = str(ckpt["model_name"])
        self.classes = list(ckpt["classes"])
        self.image_size = int(ckpt["image_size"])
        self.use_multimodal = bool(ckpt["use_multimodal"])
        self.tabular_dim = int(ckpt["tabular_dim"])
        if ckpt.get("tabular_preprocessor"):
            self.tabular_preprocessor = TabularPreprocessor.from_dict(ckpt["tabular_preprocessor"])
        meta_path = model_dir / "calibration_and_referral.json"
        if meta_path.exists():
            meta = read_json(meta_path)
            self.temperature = float(meta.get("temperature", 1.0))
            self.referral_threshold = float(meta.get("entropy_referral_threshold", 1.0))
            self.is_synthetic_model = bool(meta.get("is_synthetic", True))
        return True

    def predict_pil(
        self,
        image: Image.Image,
        age: float | None = None,
        sex: str | None = None,
        localization: str | None = None,
    ) -> PredictionResponse:
        if self.model is None:
            raise RuntimeError("Model artifact not loaded.")
        import torch

        arr = preprocess_image_np(
            image, image_size=self.image_size, mean=self.mean, std=self.std
        )
        x = torch.from_numpy(arr).unsqueeze(0)
        tab_tensor: torch.Tensor | None = None
        if self.use_multimodal:
            if self.tabular_preprocessor is not None:
                tab_vec = self.tabular_preprocessor.transform_row(
                    {"age": age, "sex": sex, "localization": localization}
                )
            else:
                tab_vec = np.zeros((self.tabular_dim,), dtype=np.float32)
            tab_tensor = torch.from_numpy(tab_vec).unsqueeze(0)

        with torch.no_grad():
            logits = self.model(x, tab_tensor).cpu().numpy()
        probs = softmax(logits / max(self.temperature, 1e-6), axis=1)[0]
        ent = float(predictive_entropy(probs[None, :])[0])
        top_idx = np.argsort(probs)[::-1][:3]
        top_preds = [
            ClassProbability(label=self.classes[int(i)], probability=float(probs[int(i)]))
            for i in top_idx
        ]
        return PredictionResponse(
            top_predictions=top_preds,
            entropy=ent,
            referral_recommended=bool(ent >= self.referral_threshold),
            referral_threshold=self.referral_threshold,
            temperature=self.temperature,
            model_name=self.model_name,
            is_synthetic_model=self.is_synthetic_model,
            disclaimer=RESEARCH_DISCLAIMER,
        )


_FILE_REQUIRED = File(...)


def create_app(bundle: InferenceBundle | None = None) -> FastAPI:
    """Create FastAPI app; uploads are processed strictly in memory and never stored."""
    app = FastAPI(
        title="Dermoscopy Research Inference API",
        version="0.1.0",
        description=RESEARCH_DISCLAIMER,
    )
    active_bundle = bundle if bundle is not None else InferenceBundle()
    if bundle is None:
        model_dir = Path(os.environ.get("DERMOSCOPY_MODEL_DIR", "artifacts/models"))
        active_bundle.load_from_dir(model_dir)
    app.state.bundle = active_bundle

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        b: InferenceBundle = app.state.bundle
        return HealthResponse(
            status="ok",
            model_loaded=b.model is not None,
            model_name=b.model_name,
            disclaimer=RESEARCH_DISCLAIMER,
        )

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(
        file: UploadFile = _FILE_REQUIRED,
        age: float | None = Form(default=None),
        sex: str | None = Form(default=None),
        localization: str | None = Form(default=None),
    ) -> PredictionResponse:
        b: InferenceBundle = app.state.bundle
        if b.model is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Train/export first.")
        if file.content_type not in b.allowed_mime_types:
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported file type '{file.content_type}'. Allowed: {sorted(b.allowed_mime_types)}",
            )
        # Read strictly into memory; never write user uploads to disk.
        raw_bytes = await file.read(b.max_upload_bytes + 1)
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw_bytes) > b.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum allowed size of {b.max_upload_bytes} bytes.",
            )
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb = img.convert("RGB")
                return b.predict_pil(rgb, age=age, sex=sex, localization=localization)
        except UnidentifiedImageError as exc:
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc
        finally:
            await file.close()

    return app


app = create_app()
