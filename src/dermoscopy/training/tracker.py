"""MLflow experiment tracker and simple local JSON model registry."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dermoscopy.logging_utils import get_git_commit, get_logger, read_json, write_json

logger = get_logger(__name__)


class ExperimentTracker:
    """Record runs to MLflow (when installed) and always append to a local JSON registry."""

    def __init__(
        self,
        tracking_uri: str = "file:./mlruns",
        experiment_name: str = "dermoscopy-research",
        registry_path: Path = Path("artifacts/model_registry.json"),
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.registry_path = registry_path
        self._mlflow: Any = None
        try:
            import mlflow

            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(experiment_name)
            self._mlflow = mlflow
        except Exception as exc:
            logger.info("MLflow unavailable (%s); using local JSON registry only.", exc)

    def log_run(
        self,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, float],
        manifest_hash: str,
        seed: int,
        artifacts: list[Path] | None = None,
        tags: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Log one run with git commit, data manifest hash, seed, params, metrics, artifacts."""
        commit = get_git_commit()
        flat_params = {
            **{str(k): str(v) for k, v in params.items()},
            "git_commit": commit,
            "manifest_hash": manifest_hash,
            "seed": str(seed),
        }
        mlflow_run_id: str | None = None
        if self._mlflow is not None:
            try:
                with self._mlflow.start_run(run_name=run_name) as run:
                    mlflow_run_id = run.info.run_id
                    self._mlflow.log_params(flat_params)
                    clean_metrics = {
                        k: float(v)
                        for k, v in metrics.items()
                        if v is not None and v == v  # filter NaN
                    }
                    self._mlflow.log_metrics(clean_metrics)
                    if tags:
                        self._mlflow.set_tags(tags)
                    for art in artifacts or []:
                        if art.exists():
                            self._mlflow.log_artifact(str(art))
            except Exception as exc:
                logger.warning("MLflow logging failed for %s: %s", run_name, exc)

        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "run_name": run_name,
            "mlflow_run_id": mlflow_run_id,
            "git_commit": commit,
            "manifest_hash": manifest_hash,
            "seed": seed,
            "params": params,
            "metrics": {k: float(v) for k, v in metrics.items() if v is not None},
            "artifacts": [str(a) for a in (artifacts or [])],
            "tags": tags or {},
        }
        self._append_registry(record)
        return record

    def _append_registry(self, record: dict[str, Any]) -> None:
        if self.registry_path.exists():
            entries = read_json(self.registry_path)
            if not isinstance(entries, list):
                entries = []
        else:
            entries = []
        entries.append(record)
        write_json(self.registry_path, entries)
