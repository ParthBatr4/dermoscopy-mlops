"""Ablation runner: 2-fold screening, 5-fold confirmation, PanDerm audit, ensemble check."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dermoscopy.config import AppConfig
from dermoscopy.logging_utils import get_logger, read_json, write_json
from dermoscopy.models.panderm_probe import check_panderm_readiness
from dermoscopy.training.ensemble import evaluate_ensemble_significance
from dermoscopy.training.tracker import ExperimentTracker
from dermoscopy.training.trainer import train_one_split

logger = get_logger(__name__)


def run_ablations(config: AppConfig) -> dict[str, Any]:
    """Screen experiments on `screen_folds`, confirm top-2 finalists on `confirm_folds`."""
    manifests_dir = Path(config.data.manifests_dir)
    df = pd.read_csv(manifests_dir / "splits.csv")
    dev_df = df.loc[df["partition"] == "dev"].copy().reset_index(drop=True)
    audit = read_json(manifests_dir / "audit_manifest.json")
    manifest_hash = str(audit.get("manifest_hash", "unknown"))

    tracker = ExperimentTracker(
        tracking_uri=config.deployment.mlflow_tracking_uri,
        experiment_name=config.deployment.mlflow_experiment,
        registry_path=Path(config.deployment.artifacts_dir) / "model_registry.json",
    )

    available_folds = sorted(int(f) for f in dev_df["fold"].unique() if int(f) >= 0)
    screen_folds = available_folds[: min(config.ablation.screen_folds, len(available_folds))]
    confirm_folds = available_folds[: min(config.ablation.confirm_folds, len(available_folds))]

    screening_results: list[dict[str, Any]] = []
    for exp in config.ablation.experiments:
        fold_scores: list[float] = []
        for fold in screen_folds:
            tr = dev_df.loc[dev_df["fold"] != fold]
            va = dev_df.loc[dev_df["fold"] == fold]
            res = train_one_split(
                tr,
                va,
                config=config,
                fold=fold,
                seed=config.project.seed + fold,
                model_name=exp.model_name,
                loss_name=exp.loss_name,
                use_augmentation=exp.use_augmentation,
                use_multimodal=exp.use_multimodal,
                image_size=exp.image_size,
                pretrained=exp.pretrained,
            )
            fold_scores.append(res.best_val_balanced_accuracy)
        mean_ba = float(np.mean(fold_scores))
        std_ba = float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0
        entry = {
            "name": exp.name,
            "stage": "screen",
            "n_folds": len(screen_folds),
            "model_name": exp.model_name,
            "loss_name": exp.loss_name,
            "use_augmentation": exp.use_augmentation,
            "use_multimodal": exp.use_multimodal,
            "image_size": exp.image_size,
            "pretrained": exp.pretrained,
            "mean_balanced_accuracy": mean_ba,
            "std_balanced_accuracy": std_ba,
            "fold_scores": fold_scores,
        }
        screening_results.append(entry)
        tracker.log_run(
            run_name=f"ablate_screen_{exp.name}",
            params=exp.model_dump(),
            metrics={"screen_balanced_accuracy_mean": mean_ba, "screen_balanced_accuracy_std": std_ba},
            manifest_hash=manifest_hash,
            seed=config.project.seed,
            tags={"stage": "ablate_screen", "is_synthetic": str(config.data.is_synthetic)},
        )
        logger.info("Screen %-32s | mean_bal_acc=%.4f ± %.4f", exp.name, mean_ba, std_ba)

    # Confirm top-2 finalists on confirm_folds (5 in full runs).
    ranked = sorted(screening_results, key=lambda r: r["mean_balanced_accuracy"], reverse=True)
    finalists = ranked[: min(2, len(ranked))]

    confirm_results: list[dict[str, Any]] = []
    oof_store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for fin in finalists:
        fold_scores = []
        oof_probs_list: list[np.ndarray] = []
        oof_labels_list: list[np.ndarray] = []
        oof_groups_list: list[str] = []
        for fold in confirm_folds:
            tr = dev_df.loc[dev_df["fold"] != fold]
            va = dev_df.loc[dev_df["fold"] == fold]
            res = train_one_split(
                tr,
                va,
                config=config,
                fold=fold,
                seed=config.project.seed + fold,
                model_name=fin["model_name"],
                loss_name=fin["loss_name"],
                use_augmentation=fin["use_augmentation"],
                use_multimodal=fin["use_multimodal"],
                image_size=fin["image_size"],
                pretrained=fin["pretrained"],
            )
            fold_scores.append(res.best_val_balanced_accuracy)
            oof_probs_list.append(res.val_probs)
            oof_labels_list.append(res.val_labels)
            oof_groups_list.extend(res.val_groups)
        mean_ba = float(np.mean(fold_scores))
        std_ba = float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0
        confirm_results.append(
            {
                "name": fin["name"],
                "stage": "confirm",
                "n_folds": len(confirm_folds),
                "model_name": fin["model_name"],
                "loss_name": fin["loss_name"],
                "use_augmentation": fin["use_augmentation"],
                "use_multimodal": fin["use_multimodal"],
                "image_size": fin["image_size"],
                "pretrained": fin["pretrained"],
                "mean_balanced_accuracy": mean_ba,
                "std_balanced_accuracy": std_ba,
                "fold_scores": fold_scores,
            }
        )
        oof_store[fin["name"]] = (
            np.concatenate(oof_labels_list, axis=0),
            np.concatenate(oof_probs_list, axis=0),
            np.asarray(oof_groups_list),
        )
        logger.info("Confirm %-31s | mean_bal_acc=%.4f ± %.4f", fin["name"], mean_ba, std_ba)

    confirm_ranked = sorted(confirm_results, key=lambda r: r["mean_balanced_accuracy"], reverse=True)
    winner = confirm_ranked[0]

    ensemble_check: dict[str, Any] | None = None
    if len(confirm_ranked) >= 2:
        n1, n2 = confirm_ranked[0]["name"], confirm_ranked[1]["name"]
        y1, p1, g1 = oof_store[n1]
        _, p2, _ = oof_store[n2]
        ensemble_check = evaluate_ensemble_significance(
            y_true=y1,
            best_probs=p1,
            candidate_probs=p2,
            groups=g1,
            n_bootstrap=config.ablation.ensemble_bootstrap_samples,
            seed=config.project.seed,
        )
        ensemble_check["models"] = [n1, n2]
        logger.info("Ensemble gate: %s", ensemble_check["decision_reason"])

    panderm_status = check_panderm_readiness(config.panderm.weights_path)

    # Freeze winning config into configs/final.yaml snapshot under artifacts/.
    frozen_dict = config.model_dump()
    frozen_dict["training"]["model_name"] = winner["model_name"]
    frozen_dict["training"]["loss_name"] = winner["loss_name"]
    frozen_dict["training"]["use_multimodal"] = winner["use_multimodal"]
    frozen_dict["training"]["pretrained"] = winner["pretrained"]
    frozen_dict["preprocessing"]["use_augmentation"] = winner["use_augmentation"]
    frozen_dict["data"]["image_size"] = winner["image_size"]
    frozen_path = Path(config.deployment.artifacts_dir) / "frozen_config.yaml"
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text(yaml.safe_dump(frozen_dict, sort_keys=False), encoding="utf-8")

    payload = {
        "is_synthetic": config.data.is_synthetic,
        "selection_metric": config.training.selection_metric,
        "screen_folds": len(screen_folds),
        "confirm_folds": len(confirm_folds),
        "screening": screening_results,
        "confirmed": confirm_results,
        "winner": winner,
        "ensemble_check": ensemble_check,
        "panderm_probe": panderm_status,
        "frozen_config_path": str(frozen_path),
    }
    out_path = Path(config.deployment.artifacts_dir) / "ablation_results.json"
    write_json(out_path, payload)
    return payload
