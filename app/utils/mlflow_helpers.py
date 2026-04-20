"""
app/utils/mlflow_helpers.py
All MLflow interactions: connectivity, logging, registry, promotion.
"""

import logging
import socket
from datetime import datetime

from config.settings import (
    MLFLOW_TRACKING_URI,
    MLFLOW_EXPERIMENT,
    MLFLOW_MODEL_NAME,
    TRAINER_NAME,
    CLASS_NAMES,
)

logger = logging.getLogger("mlflow_helpers")


# ── Connectivity ──────────────────────────────────────────────

def mlflow_available() -> bool:
    """Return True if the MLflow tracking server is reachable."""
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.MlflowClient().search_experiments()
        return True
    except Exception:
        return False


# ── Run logging & model registration ─────────────────────────

def mlflow_log_run(
    params: dict,
    metrics: dict,
    model_path: str,
    run_name: str | None = None,
) -> tuple[str | None, str | None]:
    """
    Log a completed training run to MLflow and register the model.
    Returns (run_id, model_version) or (None, None) on failure.
    """
    try:
        import mlflow
        import numpy as np
        from mlflow.models import infer_signature
        from ultralytics import YOLO

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment(MLFLOW_EXPERIMENT)
        run_name = run_name or f"{TRAINER_NAME}_{datetime.now().strftime('%Y%m%d_%H%M')}"

        with mlflow.start_run(run_name=run_name) as run:
            # Tags
            mlflow.set_tag("trainer",   TRAINER_NAME)
            mlflow.set_tag("hostname",  socket.gethostname())
            mlflow.set_tag("timestamp", datetime.now().isoformat())

            # Params & metrics
            for k, v in params.items():
                mlflow.log_param(k, v)
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, v)
            if "per_class" in metrics:
                for cname, vals in metrics["per_class"].items():
                    for mk, mv in vals.items():
                        mlflow.log_metric(f"{cname}_{mk}", mv)

            # Raw .pt artifact
            if __import__("os").path.exists(model_path):
                mlflow.log_artifact(model_path, artifact_path="weights")

            # Pyfunc wrapper for registry
            class _YOLOWrapper(mlflow.pyfunc.PythonModel):
                def load_context(self, context):
                    self.model = YOLO(context.artifacts["model_file"])

                def predict(self, context, model_input):
                    if isinstance(model_input, np.ndarray) and len(model_input.shape) == 3:
                        model_input = [model_input]
                    results = self.model(model_input, verbose=False)
                    return [r.tojson() for r in results]

            dummy_input  = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            dummy_output = _YOLOWrapper().predict(None, [dummy_input])
            signature    = infer_signature([dummy_input], dummy_output)

            mlflow.pyfunc.log_model(
                artifact_path="waste_detector_model",
                python_model=_YOLOWrapper(),
                artifacts={"model_file": model_path},
                signature=signature,
                registered_model_name=MLFLOW_MODEL_NAME,
                pip_requirements=["ultralytics>=8.2", "torch", "opencv-python"],
                input_example=dummy_input[:320, :320, :],
            )

            run_id = run.info.run_id
            logger.info(f"Model registered as '{MLFLOW_MODEL_NAME}'")

        # Determine the version that was just registered
        from mlflow.tracking import MlflowClient
        client   = MlflowClient()
        versions = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
        version  = max(int(v.version) for v in versions) if versions else None
        return run_id, str(version) if version else None

    except Exception as exc:
        logger.error(f"MLflow log/register failed: {exc}", exc_info=True)
        return None, None


# ── Production model download ─────────────────────────────────

def mlflow_get_production_model_path() -> str | None:
    """
    Download the Production (or latest) model from the MLflow registry.
    Returns a local .pt path or None.
    """
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = MlflowClient()

        versions = client.get_latest_versions(MLFLOW_MODEL_NAME, stages=["Production"])
        if not versions:
            versions = client.get_latest_versions(MLFLOW_MODEL_NAME, stages=["Staging"])
        if not versions:
            all_v    = client.search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
            versions = [sorted(all_v, key=lambda v: int(v.version), reverse=True)[0]] if all_v else []
        if not versions:
            return None

        run_id    = versions[0].run_id
        artifacts = client.list_artifacts(run_id, path="weights")
        pt_art    = next((a for a in artifacts if a.path.endswith(".pt")), None)
        if pt_art is None:
            return None

        local = mlflow.artifacts.download_artifacts(f"runs:/{run_id}/{pt_art.path}")
        return local if local.endswith(".pt") else None

    except Exception as exc:
        logger.warning(f"MLflow production load failed: {exc}")
        return None


# ── Stage promotion ───────────────────────────────────────────

def mlflow_set_production(run_id: str, version: str) -> bool:
    """Promote a registered model version to the Production stage."""
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        MlflowClient().transition_model_version_stage(
            name=MLFLOW_MODEL_NAME,
            version=str(version),
            stage="Production",
            archive_existing_versions=True,
        )
        return True
    except Exception:
        return False


# ── List recent runs ──────────────────────────────────────────

def mlflow_list_runs(n: int = 10) -> list[dict]:
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.MlflowClient()
        exp    = client.get_experiment_by_name(MLFLOW_EXPERIMENT)
        if exp is None:
            return []
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["start_time DESC"],
            max_results=n,
        )
        return [
            {
                "run_id":    r.info.run_id[:8],
                "name":      r.info.run_name or "—",
                "trainer":   r.data.tags.get("trainer", "?"),
                "map50":     r.data.metrics.get("map50",     0),
                "map50_95":  r.data.metrics.get("map50_95",  0),
                "precision": r.data.metrics.get("precision", 0),
                "recall":    r.data.metrics.get("recall",    0),
                "ts": datetime.fromtimestamp(r.info.start_time / 1000).strftime("%m/%d %H:%M"),
            }
            for r in runs
        ]
    except Exception:
        return []


# ── List registered model versions ───────────────────────────

def mlflow_list_model_versions() -> list[dict]:
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        versions = MlflowClient().search_model_versions(f"name='{MLFLOW_MODEL_NAME}'")
        return [
            {
                "version": v.version,
                "stage":   v.current_stage,
                "run_id":  v.run_id[:8],
                "created": datetime.fromtimestamp(v.creation_timestamp / 1000).strftime("%m/%d %H:%M"),
            }
            for v in sorted(versions, key=lambda x: int(x.version), reverse=True)
        ]
    except Exception:
        return []
