"""Project-wide constants and safety guardrails."""

from __future__ import annotations

RESEARCH_DISCLAIMER: str = (
    "RESEARCH PROJECT ONLY — NOT A MEDICAL DEVICE. "
    "Outputs are for academic research and software benchmarking only and must "
    "not be used for clinical diagnosis, treatment, or patient triage."
)

HAM10000_CLASSES: tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
POSITIVE_CLASS: str = "mel"
FORBIDDEN_FEATURES: frozenset[str] = frozenset({"dx_type", "lesion_id", "image_id"})

IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
ALLOWED_MIME_TYPES: frozenset[str] = frozenset({"image/jpeg", "image/png", "image/webp"})
MAX_UPLOAD_BYTES_DEFAULT: int = 5 * 1024 * 1024

PANDERM_METADATA: dict[str, str] = {
    "checkpoint_repo": "SiyuanYan1/PanDerm",
    "license": "CC-BY-NC-4.0 / CC-BY-NC-ND-4.0 (non-commercial academic research only)",
    "pretraining_scale": "~2.1M multimodal dermatology images across 11 institutions",
    "overlap_status": "UNVERIFIED_POTENTIAL_OVERLAP",
    "overlap_note": (
        "Public GitHub issue SiyuanYan1/PanDerm#17 flags potential overlap between "
        "PanDerm base pretraining corpora and HAM10000/DermaMNIST. Linear-probe "
        "results on HAM10000 must be flagged as potentially optimistically biased "
        "until pretraining manifest exclusion is verified."
    ),
}
