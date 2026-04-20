"""
app/pages/done.py
Stage: done — show treat/punishment result and offer next action.
"""

import cv2
import streamlit as st

from app.utils.drawing import draw_boxes_pil
from config.settings import LBL_TRAIN
import os


def render() -> None:
    image   = st.session_state.image
    message = st.session_state.message

    if message == "treat":
        st.markdown(
            "<div class='reward-box'><h2 style='color:#2fff7e;margin:0'>🎁 TREAT! +10 pts</h2>"
            "<p style='margin:8px 0 0;color:#aaa'>Saved as training sample.</p></div>",
            unsafe_allow_html=True,
        )
        if st.session_state.pred_boxes:
            st.image(draw_boxes_pil(image, st.session_state.pred_boxes), caption="✅ Saved", use_container_width=True)
        else:
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="✅ Background saved", use_container_width=True)

    elif message == "punish":
        st.markdown(
            "<div class='punish-box'><h2 style='color:#ff4040;margin:0'>👊 PUNISHMENT! -5 pts</h2>"
            "<p style='margin:8px 0 0;color:#aaa'>Correction saved as hard negative.</p></div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.image(draw_boxes_pil(image, st.session_state.pred_boxes), caption="❌ Wrong")
        with c2:
            st.image(draw_boxes_pil(image, st.session_state.edited_boxes), caption="✅ Correction")

    elif message == "punish_nothing":
        st.markdown(
            "<div class='punish-box'><h2 style='color:#ff4040;margin:0'>🚫 FALSE DETECTION! -5 pts</h2>"
            "<p style='margin:8px 0 0;color:#aaa'>Background hard negative saved.</p></div>",
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.image(draw_boxes_pil(image, st.session_state.pred_boxes), caption="❌ Hallucination")
        with c2:
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="✅ Reality")

    st.divider()
    fb_now = len([f for f in os.listdir(LBL_TRAIN) if f.endswith(".txt")])
    st.markdown(
        f"<div class='info-box'>📦 <b>{fb_now}</b> samples. Sidebar → 🚀 Retrain!</div>",
        unsafe_allow_html=True,
    )

    has_next = (
        st.session_state.input_mode == "multi_image"
        and st.session_state.current_idx < len(st.session_state.images) - 1
    )
    next_label = "▶️ Next Image" if has_next else "🔄 Upload New"

    c1, c2 = st.columns(2)
    with c1:
        if st.button(next_label, use_container_width=True):
            if has_next:
                st.session_state.current_idx += 1
                st.session_state.stage        = "predict"
            else:
                st.session_state.stage       = "upload"
                st.session_state.images      = []
                st.session_state.image_names = []
            _reset_image_state()
            st.rerun()

    with c2:
        if st.session_state.input_mode == "video":
            if st.button("⏭️ Next Frame", use_container_width=True):
                _advance_video_frame()
        else:
            if st.button("🔁 Re-predict Same", use_container_width=True):
                st.session_state.stage = "predict"
                st.rerun()


def _reset_image_state():
    st.session_state.image        = None
    st.session_state.pred_boxes   = []
    st.session_state.edited_boxes = []
    st.session_state.message      = ""
    st.session_state.manual_json  = "[]"


def _advance_video_frame():
    detections = st.session_state.video_frames
    nxt        = st.session_state.video_frame_idx + 1
    if nxt < len(detections):
        _, frm, bxs = detections[nxt]
        st.session_state.video_frame_idx = nxt
        st.session_state.image           = frm
        st.session_state.pred_boxes      = bxs
        st.session_state.edited_boxes    = [(b[0], b[1], b[2], b[3], b[4]) for b in bxs]
        st.session_state.message         = ""
        st.session_state.stage           = "video_review"
    else:
        st.session_state.stage = "video_done"
    st.rerun()
