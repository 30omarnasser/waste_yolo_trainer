"""
app/model_loader.py
Handles loading the YOLO model at startup (local or MLflow production).
"""

import streamlit as st
from ultralytics import YOLO

from config.settings import MODEL_PATH, USE_MLFLOW_PRODUCTION_MODEL
from app.utils.mlflow_helpers import mlflow_available, mlflow_get_production_model_path


@st.cache_resource
def _get_model(path: str) -> YOLO:
    return YOLO(path)


def load_model_on_startup() -> None:
    """
    Called once at startup. Resolves which model file to use, then caches it.
    Also performs a one-time MLflow connectivity check.
    """
    # ── MLflow check (run once) ──────────────────────────────
    if st.session_state.mlflow_ok is None:
        st.session_state.mlflow_ok = mlflow_available()

    # ── Model resolution ─────────────────────────────────────
    if st.session_state.model is not None:
        return  # already loaded

    model_path = MODEL_PATH

    if USE_MLFLOW_PRODUCTION_MODEL:
        with st.spinner("🔄 Loading Production model from MLflow registry..."):
            prod_path = mlflow_get_production_model_path()
            if prod_path:
                model_path = prod_path
                st.session_state.model_is_retrained = True

    st.session_state.model_path = model_path

    try:
        st.session_state.model = _get_model(model_path)
    except Exception as exc:
        st.error(f"❌ Could not load model: {exc}")
        st.stop()


def reload_model(path: str) -> None:
    """Force-reload the model from a new path (after retrain or manual switch)."""
    st.cache_resource.clear()
    st.session_state.model = YOLO(path)
    st.session_state.model_path = path
