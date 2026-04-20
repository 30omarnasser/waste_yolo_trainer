"""
app/pages/video_done.py
Stage: video_done — shown after all video frames have been reviewed.
"""

import os
import streamlit as st

from config.settings import LBL_TRAIN


def render() -> None:
    fb_now = len([f for f in os.listdir(LBL_TRAIN) if f.endswith(".txt")])

    st.markdown(
        "<div class='reward-box'><h2 style='color:#2fff7e;margin:0'>🎬 Video Done!</h2>"
        "<p style='margin:8px 0 0;color:#aaa'>All frames reviewed.</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div class='info-box'>📦 <b>{fb_now}</b> samples. Sidebar → 🚀 Retrain!</div>",
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 Upload New", use_container_width=True):
            st.session_state.stage        = "upload"
            st.session_state.video_frames = []
            st.rerun()
    with c2:
        if st.button("🔁 Re-review", use_container_width=True):
            detections = st.session_state.video_frames
            if detections:
                _, frm, bxs = detections[0]
                st.session_state.video_frame_idx = 0
                st.session_state.image           = frm
                st.session_state.pred_boxes      = bxs
                st.session_state.stage           = "video_review"
                st.rerun()
