"""
app/state.py
Centralised session-state initialisation.
"""

import streamlit as st
from app.utils.io import load_log


def init_state() -> None:
    """Populate st.session_state with defaults on first load."""
    defaults = {
        "model_path":         None,          # filled by model_loader
        "model":              None,
        "image":              None,
        "images":             [],
        "image_name":         "",
        "image_names":        [],
        "current_idx":        0,
        "pred_boxes":         [],
        "edited_boxes":       [],
        "log":                load_log(),
        "score":              0,
        "stage":              "upload",
        "message":            "",
        "manual_json":        "[]",
        "video_frames":       [],
        "video_frame_idx":    0,
        "input_mode":         "image",
        "model_is_retrained": False,
        "last_map50":         None,
        "prev_map50":         None,
        "mlflow_ok":          None,
        "last_run_id":        None,
        "last_mlflow_ver":    None,
        "batch_summary":      None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
