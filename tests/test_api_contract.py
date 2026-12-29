"""Inference API contract tests: schema, validation, size limit, zero upload persistence."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from dermoscopy.constants import RESEARCH_DISCLAIMER
from dermoscopy.deployment.api import InferenceBundle, create_app


class _DummyTorchModel:
    def __call__(self, x: object, tab: object = None) -> object:
        import torch

        return torch.tensor([[0.1, 0.2, 0.3, 0.0, 1.5, 0.9, -0.2]], dtype=torch.float32)


def _png_bytes(size: tuple[int, int] = (32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 80, 60)).save(buf, format="PNG")
    return buf.getvalue()


def _make_client(tmp_path: Path, max_bytes: int = 100_000) -> TestClient:
    bundle = InferenceBundle()
    try:
        import torch  # noqa: F401
    except ImportError:
        bundle.model = None
    else:
        bundle.model = _DummyTorchModel()
    bundle.model_name = "dummy_test"
    bundle.image_size = 32
    bundle.temperature = 1.2
    bundle.referral_threshold = 1.0
    bundle.max_upload_bytes = max_bytes
    _ = tmp_path
    return TestClient(create_app(bundle))


def test_health_includes_disclaimer(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["disclaimer"] == RESEARCH_DISCLAIMER


def test_predict_contract_and_no_disk_storage(tmp_path: Path, monkeypatch: object) -> None:
    import pytest

    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    client = _make_client(tmp_path)
    before = set(tmp_path.rglob("*"))
    resp = client.post(
        "/predict",
        files={"file": ("secret_patient_lesion.png", _png_bytes(), "image/png")},
        data={"age": "58", "sex": "male", "localization": "back"},
    )
    after = set(tmp_path.rglob("*"))
    assert resp.status_code == 200
    assert before == after  # Uploaded image MUST NOT be saved anywhere.

    body = resp.json()
    assert len(body["top_predictions"]) == 3
    assert body["disclaimer"] == RESEARCH_DISCLAIMER
    assert isinstance(body["referral_recommended"], bool)


def test_predict_rejects_bad_mime_and_oversized_upload(tmp_path: Path) -> None:
    import pytest

    pytest.importorskip("torch")
    client = _make_client(tmp_path, max_bytes=20)
    bad_mime = client.post("/predict", files={"file": ("note.txt", b"hello", "text/plain")})
    assert bad_mime.status_code == 415

    too_big = client.post("/predict", files={"file": ("big.png", _png_bytes((64, 64)), "image/png")})
    assert too_big.status_code == 413
