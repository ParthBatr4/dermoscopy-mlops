"""Streamlit demo UI showing top-3 calibrated probabilities, Grad-CAM, referral flag, disclaimer."""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
from PIL import Image

from dermoscopy.constants import RESEARCH_DISCLAIMER
from dermoscopy.data.preprocessing import preprocess_image_np
from dermoscopy.deployment.api import InferenceBundle
from dermoscopy.evaluation.explainability import compute_gradcam_heatmap


def main() -> None:
    import matplotlib.cm as cm
    import streamlit as st
    import torch

    st.set_page_config(page_title="Dermoscopy Research Demo", layout="centered")
    st.warning(RESEARCH_DISCLAIMER)
    st.title("Dermoscopy Research Classifier (Demo)")

    model_dir = Path(os.environ.get("DERMOSCOPY_MODEL_DIR", "artifacts/models"))
    bundle = InferenceBundle()
    loaded = bundle.load_from_dir(model_dir)
    if not loaded:
        st.error(f"No model checkpoint found in `{model_dir}/best_fold0.pt`. Run the pipeline first.")
        st.stop()

    if bundle.is_synthetic_model:
        st.info("Loaded model was trained on **synthetic benchmark data**, not real HAM10000.")

    uploaded = st.file_uploader("Upload a dermoscopy image (processed in memory, never saved)", type=["jpg", "jpeg", "png", "webp"])
    col1, col2, col3 = st.columns(3)
    age = col1.number_input("Age (optional)", min_value=0, max_value=110, value=55)
    sex = col2.selectbox("Sex (optional)", ["unknown", "female", "male"])
    loc = col3.selectbox(
        "Body site (optional)",
        ["unknown", "back", "lower extremity", "trunk", "upper extremity", "abdomen", "face", "chest"],
    )

    if uploaded is not None:
        raw = uploaded.read()
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
        resp = bundle.predict_pil(rgb, age=float(age), sex=sex, localization=loc)

        st.subheader("Top-3 Calibrated Probabilities")
        for item in resp.top_predictions:
            st.progress(min(1.0, max(0.0, item.probability)), text=f"{item.label}: {item.probability:.3f}")

        if resp.referral_recommended:
            st.error(
                f"Referral Flag: **REFER FOR EXPERT REVIEW** "
                f"(entropy={resp.entropy:.3f} >= threshold={resp.referral_threshold:.3f})"
            )
        else:
            st.success(
                f"Referral Flag: **LOW UNCERTAINTY** "
                f"(entropy={resp.entropy:.3f} < threshold={resp.referral_threshold:.3f})"
            )

        # Compute Grad-CAM overlay using the exact shared preprocessing module.
        resized = rgb.resize((bundle.image_size, bundle.image_size))
        x_np = preprocess_image_np(resized, image_size=bundle.image_size, mean=bundle.mean, std=bundle.std)
        x_t = torch.from_numpy(x_np).unsqueeze(0)
        tab_t = None
        if bundle.use_multimodal and bundle.tabular_preprocessor is not None:
            tab_vec = bundle.tabular_preprocessor.transform_row(
                {"age": float(age), "sex": sex, "localization": loc}
            )
            tab_t = torch.from_numpy(tab_vec).unsqueeze(0)
        top_idx = bundle.classes.index(resp.top_predictions[0].label)
        cam = compute_gradcam_heatmap(bundle.model, x_t, top_idx, tab_t)
        heatmap_rgb = (cm.jet(cam)[..., :3] * 255).astype(np.uint8)
        base_np = np.asarray(resized, dtype=np.float32)
        overlay = np.clip(0.55 * base_np + 0.45 * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)

        c_left, c_right = st.columns(2)
        c_left.image(resized, caption="Input (resized)", use_container_width=True)
        c_right.image(overlay, caption="Grad-CAM Overlay (top predicted class)", use_container_width=True)


if __name__ == "__main__":
    main()
