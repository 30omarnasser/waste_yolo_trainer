"""
app/pages/predict.py
Stage: predict — runs inference on the current image and moves to review.
"""

import streamlit as st

from app.utils.inference import run_inference


def render() -> None:
    idx  = st.session_state.current_idx
    name = (
        st.session_state.image_names[idx]
        if idx < len(st.session_state.image_names)
        else "image"
    )
    st.markdown(f"## 🔍 Detecting — `{name}`")

    with st.spinner("Running inference..."):
        image = st.session_state.images[idx]
        boxes = run_inference(st.session_state.model, image)

    st.session_state.image_name   = name
    st.session_state.image        = image
    st.session_state.pred_boxes   = boxes
    st.session_state.edited_boxes = [(b[0], b[1], b[2], b[3], b[4]) for b in boxes]
    st.session_state.stage        = "review"
    st.rerun()
