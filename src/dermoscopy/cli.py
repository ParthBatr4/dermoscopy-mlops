"""Single idempotent CLI entry point for all dermoscopy pipeline stages."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import softmax
from torch.utils.data import DataLoader

from dermoscopy.config import AppConfig, load_config
from dermoscopy.data.audit import resolve_image_path, run_audit
from dermoscopy.data.dataset import DermoscopyDataset
from dermoscopy.data.preprocessing import TabularPreprocessor
from dermoscopy.data.splits import create_splits
from dermoscopy.data.synthetic import generate_synthetic_dataset
from dermoscopy.deployment.export_onnx import export_and_benchmark_onnx, load_checkpoint_model
from dermoscopy.evaluation.calibration import evaluate_calibration, fit_temperature
from dermoscopy.evaluation.explainability import generate_gradcam_audit
from dermoscopy.evaluation.metrics import compute_classification_metrics, grouped_bootstrap_cis
from dermoscopy.evaluation.robustness import run_robustness_suite
from dermoscopy.evaluation.selective import (
    evaluate_selective_prediction,
    predictive_entropy,
    select_referral_threshold_on_val,
)
from dermoscopy.evaluation.slices import compute_slice_analysis
from dermoscopy.logging_utils import get_logger, read_json, write_json
from dermoscopy.reporting.report import generate_report
from dermoscopy.training.ablations import run_ablations
from dermoscopy.training.leakage import run_leakage_experiment
from dermoscopy.training.tracker import ExperimentTracker
from dermoscopy.training.trainer import (
    get_device,
    predict_loader,
    predict_mc_dropout,
    train_one_split,
)

logger = get_logger(__name__)


def _stage_synthetic(config: AppConfig) -> dict[str, Any]:
    if not config.data.is_synthetic:
        logger.info("Real-data mode configured; skipping synthetic generation.")
        return {"skipped": True}
    return generate_synthetic_dataset(
        output_dir=Path(config.data.metadata_csv).parent,
        image_size=config.data.image_size,
        seed=config.project.seed,
        classes=tuple(config.data.classes),
    )


def _stage_train(config: AppConfig) -> dict[str, Any]:
    """Train CV folds on dev partition, fit calibration T and referral threshold on OOF val only."""
    manifests_dir = Path(config.data.manifests_dir)
    model_dir = Path(config.deployment.model_dir)
    artifacts_dir = Path(config.deployment.artifacts_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Use frozen config from ablation stage if present.
    frozen_cfg_path = artifacts_dir / "frozen_config.yaml"
    train_cfg = load_config(frozen_cfg_path, base_config_path=None) if frozen_cfg_path.exists() else config

    df = pd.read_csv(manifests_dir / "splits.csv")
    dev_df = df.loc[df["partition"] == "dev"].copy().reset_index(drop=True)
    audit = read_json(manifests_dir / "audit_manifest.json")
    manifest_hash = str(audit.get("manifest_hash", "unknown"))

    folds = sorted(int(f) for f in dev_df["fold"].unique() if int(f) >= 0)
    oof_logits: list[np.ndarray] = []
    oof_labels: list[np.ndarray] = []
    oof_groups: list[str] = []
    oof_ids: list[str] = []
    fold_metrics: list[dict[str, Any]] = []

    best_fold_idx = folds[0]
    best_fold_score = -1.0

    for fold in folds:
        tr = dev_df.loc[dev_df["fold"] != fold]
        va = dev_df.loc[dev_df["fold"] == fold]
        ckpt_path = model_dir / f"fold_{fold}.pt"
        res = train_one_split(
            tr,
            va,
            config=train_cfg,
            fold=fold,
            seed=train_cfg.project.seed + fold,
            checkpoint_path=ckpt_path,
        )
        oof_logits.append(res.val_logits)
        oof_labels.append(res.val_labels)
        oof_groups.extend(res.val_groups)
        oof_ids.extend(res.val_image_ids)
        fold_metrics.append(
            {
                "fold": fold,
                "best_epoch": res.best_epoch,
                "balanced_accuracy": res.best_val_balanced_accuracy,
                "checkpoint": str(ckpt_path),
            }
        )
        if res.best_val_balanced_accuracy >= best_fold_score:
            best_fold_score = res.best_val_balanced_accuracy
            best_fold_idx = fold
        logger.info("Fold %d | best_epoch=%d | val_bal_acc=%.4f", fold, res.best_epoch, res.best_val_balanced_accuracy)

    # Promote best fold checkpoint as canonical serving artifact `best_fold0.pt`.
    import shutil

    best_src = model_dir / f"fold_{best_fold_idx}.pt"
    best_dst = model_dir / "best_fold0.pt"
    shutil.copy2(best_src, best_dst)

    all_oof_logits = np.concatenate(oof_logits, axis=0)
    all_oof_labels = np.concatenate(oof_labels, axis=0)

    # Fit temperature scaling and referral threshold strictly on OOF validation data.
    temperature = fit_temperature(all_oof_logits, all_oof_labels)
    cal_oof_probs = softmax(all_oof_logits / max(temperature, 1e-6), axis=1)
    pos_idx = config.data.classes.index(config.data.positive_class)
    ent_oof = predictive_entropy(cal_oof_probs)
    ref_choice = select_referral_threshold_on_val(
        all_oof_labels,
        cal_oof_probs,
        ent_oof,
        positive_idx=pos_idx,
        target_sensitivity=config.evaluation.target_melanoma_sensitivity,
    )

    # Persist OOF predictions for auditability and test-time threshold reference.
    oof_out = artifacts_dir / "oof_predictions.npz"
    np.savez_compressed(
        oof_out,
        logits=all_oof_logits,
        labels=all_oof_labels,
        groups=np.asarray(oof_groups),
        image_ids=np.asarray(oof_ids),
    )

    mean_cv_ba = float(np.mean([f["balanced_accuracy"] for f in fold_metrics]))
    std_cv_ba = (
        float(np.std([f["balanced_accuracy"] for f in fold_metrics], ddof=1))
        if len(fold_metrics) > 1
        else 0.0
    )
    calib_referral = {
        "is_synthetic": config.data.is_synthetic,
        "best_fold": best_fold_idx,
        "best_fold_balanced_accuracy": best_fold_score,
        "mean_cv_balanced_accuracy": mean_cv_ba,
        "std_cv_balanced_accuracy": std_cv_ba,
        "temperature": float(temperature),
        "entropy_referral_threshold": float(ref_choice["threshold"]),
        "val_referral_selection": ref_choice,
        "fold_metrics": fold_metrics,
        "serving_checkpoint": str(best_dst),
    }
    write_json(model_dir / "calibration_and_referral.json", calib_referral)

    tracker = ExperimentTracker(
        tracking_uri=config.deployment.mlflow_tracking_uri,
        experiment_name=config.deployment.mlflow_experiment,
        registry_path=artifacts_dir / "model_registry.json",
    )
    tracker.log_run(
        run_name=f"cv_train_{train_cfg.training.model_name}",
        params=train_cfg.training.model_dump(),
        metrics={
            "cv_mean_balanced_accuracy": mean_cv_ba,
            "cv_best_fold_balanced_accuracy": float(best_fold_score),
            "temperature": float(temperature),
            "entropy_referral_threshold": float(ref_choice["threshold"]),
        },
        manifest_hash=manifest_hash,
        seed=train_cfg.project.seed,
        artifacts=[best_dst, model_dir / "calibration_and_referral.json"],
        tags={"stage": "cv_train", "is_synthetic": str(config.data.is_synthetic)},
    )
    return calib_referral


def _stage_evaluate(config: AppConfig) -> dict[str, Any]:
    """Run frozen model ONCE on held-out test set + external val + slices + robustness + Grad-CAM."""
    manifests_dir = Path(config.data.manifests_dir)
    model_dir = Path(config.deployment.model_dir)
    artifacts_dir = Path(config.deployment.artifacts_dir)
    report_dir = Path(config.deployment.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    calib_meta = read_json(model_dir / "calibration_and_referral.json")
    temperature = float(calib_meta["temperature"])
    oof_data = np.load(artifacts_dir / "oof_predictions.npz", allow_pickle=True)
    oof_logits = oof_data["logits"]
    oof_labels = oof_data["labels"]
    oof_probs = softmax(oof_logits / max(temperature, 1e-6), axis=1)

    splits_df = pd.read_csv(manifests_dir / "splits.csv")
    test_df = splits_df.loc[splits_df["partition"] == "test"].copy().reset_index(drop=True)
    device = get_device()
    model, ckpt = load_checkpoint_model(model_dir / "best_fold0.pt", device)
    classes = list(ckpt["classes"])
    image_size = int(ckpt["image_size"])
    tab_prep = (
        TabularPreprocessor.from_dict(ckpt["tabular_preprocessor"])
        if ckpt.get("tabular_preprocessor")
        else None
    )
    eval_prep_cfg = config.preprocessing.model_copy(update={"use_augmentation": False})

    test_ds = DermoscopyDataset(
        test_df,
        classes=classes,
        image_size=image_size,
        preprocessing_cfg=eval_prep_cfg,
        tabular_preprocessor=tab_prep,
        is_train=False,
        target_col=config.data.target_col,
        image_id_col=config.data.image_id_col,
    )
    test_loader = DataLoader(test_ds, batch_size=config.training.batch_size, shuffle=False)
    test_logits, test_labels, test_ids = predict_loader(model, test_loader, device)
    test_probs = softmax(test_logits / max(temperature, 1e-6), axis=1)

    # Save raw test predictions for deterministic report regeneration.
    pred_records = pd.DataFrame(
        {
            "image_id": test_ids,
            "lesion_id": test_df[config.data.group_col].astype(str),
            "y_true": test_labels,
            "y_pred": test_probs.argmax(axis=1),
            **{f"prob_{c}": test_probs[:, i] for i, c in enumerate(classes)},
        }
    )
    pred_csv = artifacts_dir / "test_predictions.csv"
    pred_records.to_csv(pred_csv, index=False)

    # MC Dropout uncertainty on val & test.
    val_df = splits_df.loc[(splits_df["partition"] == "dev") & (splits_df["fold"] == calib_meta["best_fold"])].reset_index(drop=True)
    val_ds = DermoscopyDataset(
        val_df,
        classes=classes,
        image_size=image_size,
        preprocessing_cfg=eval_prep_cfg,
        tabular_preprocessor=tab_prep,
        is_train=False,
        target_col=config.data.target_col,
        image_id_col=config.data.image_id_col,
    )
    val_loader = DataLoader(val_ds, batch_size=config.training.batch_size, shuffle=False)
    _mc_val_p, mc_val_ent = predict_mc_dropout(model, val_loader, device, n_passes=config.evaluation.mc_dropout_samples)
    _mc_test_p, mc_test_ent = predict_mc_dropout(model, test_loader, device, n_passes=config.evaluation.mc_dropout_samples)
    val_logits_fold, val_labels_fold, _ = predict_loader(model, val_loader, device)
    val_probs_fold = softmax(val_logits_fold / max(temperature, 1e-6), axis=1)

    # Core metrics & lesion-grouped 95% bootstrap CIs.
    test_metrics = compute_classification_metrics(
        test_labels, test_probs, classes, config.data.positive_class
    )
    test_cis = grouped_bootstrap_cis(
        test_labels,
        test_probs,
        groups=test_df[config.data.group_col].astype(str).to_numpy(),
        classes=classes,
        positive_class=config.data.positive_class,
        n_bootstrap=config.evaluation.bootstrap_samples,
        seed=config.project.seed,
    )
    calibration_report = evaluate_calibration(
        test_logits, test_labels, temperature=temperature, n_bins=config.evaluation.calibration_bins
    )
    pos_idx = classes.index(config.data.positive_class)
    selective_report = evaluate_selective_prediction(
        val_labels_fold,
        val_probs_fold,
        test_labels,
        test_probs,
        positive_idx=pos_idx,
        mc_val_uncertainty=mc_val_ent,
        mc_test_uncertainty=mc_test_ent,
        target_sensitivity=config.evaluation.target_melanoma_sensitivity,
    )
    slice_report = compute_slice_analysis(
        test_df, test_labels, test_probs, classes, config.data.positive_class
    )
    robustness_report = run_robustness_suite(
        model=model,
        test_df=test_df,
        classes=classes,
        positive_class=config.data.positive_class,
        image_size=image_size,
        preprocessing_cfg=eval_prep_cfg,
        tabular_preprocessor=tab_prep,
        temperature=temperature,
        device=device,
    )

    # External validation (strictly NO retraining).
    external_metrics: dict[str, Any] | None = None
    ext_meta = Path(config.data.external_metadata_csv)
    ext_dir = Path(config.data.external_image_dir)
    if ext_meta.exists() and ext_dir.exists():
        ext_df = pd.read_csv(ext_meta)
        paths = [resolve_image_path(ext_dir, str(i)) for i in ext_df[config.data.image_id_col]]
        keep = [p is not None for p in paths]
        ext_df = ext_df.loc[keep].copy().reset_index(drop=True)
        ext_df["image_path"] = [str(p) for p in paths if p is not None]
        if not ext_df.empty:
            ext_ds = DermoscopyDataset(
                ext_df,
                classes=classes,
                image_size=image_size,
                preprocessing_cfg=eval_prep_cfg,
                tabular_preprocessor=tab_prep,
                is_train=False,
                target_col=config.data.target_col,
                image_id_col=config.data.image_id_col,
            )
            ext_loader = DataLoader(ext_ds, batch_size=config.training.batch_size, shuffle=False)
            ext_logits, ext_labels, _ = predict_loader(model, ext_loader, device)
            ext_probs = softmax(ext_logits / max(temperature, 1e-6), axis=1)
            external_metrics = compute_classification_metrics(
                ext_labels, ext_probs, classes, config.data.positive_class
            )

    gradcam_report = generate_gradcam_audit(
        model=model,
        df=test_df,
        y_true=test_labels,
        probs=test_probs,
        classes=classes,
        positive_class=config.data.positive_class,
        image_size=image_size,
        preprocessing_cfg=eval_prep_cfg,
        tabular_preprocessor=tab_prep,
        output_dir=report_dir,
        device=device,
        per_bucket=config.evaluation.gradcam_per_bucket,
    )

    payload: dict[str, Any] = {
        "is_synthetic": config.data.is_synthetic,
        "test_predictions_csv": str(pred_csv),
        "oof_reference_samples": int(len(oof_labels)),
        "oof_balanced_accuracy": float(
            compute_classification_metrics(oof_labels, oof_probs, classes, config.data.positive_class)["balanced_accuracy"]
        ),
        "test_metrics": test_metrics,
        "test_cis_95_grouped": test_cis,
        "calibration": calibration_report,
        "selective_prediction": selective_report,
        "slices": slice_report,
        "robustness": robustness_report,
        "external_validation": external_metrics,
        "gradcam_audit": gradcam_report,
    }
    write_json(artifacts_dir / "evaluation_results.json", payload)
    logger.info(
        "Evaluation complete | test_bal_acc=%.4f | ECE %.4f -> %.4f",
        test_metrics["balanced_accuracy"],
        calibration_report["before"]["ece"],
        calibration_report["after"]["ece"],
    )
    return payload


def run_stage(stage: str, config: AppConfig) -> None:
    if stage == "synthetic":
        _stage_synthetic(config)
    elif stage == "audit":
        run_audit(config)
    elif stage == "split":
        create_splits(config)
    elif stage == "leakage":
        run_leakage_experiment(config)
    elif stage == "ablate":
        run_ablations(config)
    elif stage == "train":
        _stage_train(config)
    elif stage == "evaluate":
        _stage_evaluate(config)
    elif stage == "export":
        export_and_benchmark_onnx(config)
    elif stage == "report":
        generate_report(config)
    elif stage == "all":
        for step in ("synthetic", "audit", "split", "leakage", "ablate", "train", "evaluate", "export", "report"):
            logger.info("=== Running stage: %s ===", step)
            run_stage(step, config)
    else:
        raise ValueError(f"Unknown pipeline stage: {stage}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dermoscopy",
        description="Idempotent dermoscopy research MLOps pipeline (NOT a medical device).",
    )
    parser.add_argument(
        "stage",
        choices=[
            "synthetic",
            "audit",
            "split",
            "leakage",
            "ablate",
            "train",
            "evaluate",
            "export",
            "report",
            "all",
        ],
    )
    parser.add_argument("--config", default="configs/base.yaml", help="Path to YAML config file.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run_stage(args.stage, config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
