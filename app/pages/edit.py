"""
app/pages/edit.py
Stage: edit — canvas editor for correcting bounding boxes.
"""

import json
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components

from config.settings import CLASS_NAMES
from app.utils.drawing import draw_boxes_pil
from app.utils.io import save_feedback_sample, save_log
from app.components.canvas_editor import canvas_editor_html


def render() -> None:
    image     = st.session_state.image
    img_h, img_w = image.shape[:2]

    st.markdown("## ✏️ Correct Bounding Boxes")
    st.markdown(
        "<div class='info-box'>🖱️ <b>Left-drag</b>=draw &nbsp;|&nbsp; <b>Right-click</b>=delete</div>",
        unsafe_allow_html=True,
    )

    existing  = [(b[0], b[1], b[2], b[3], b[4]) for b in st.session_state.pred_boxes]
    html_str, canvas_height = canvas_editor_html(image, existing)
    components.html(html_str, height=canvas_height + 280, scrolling=False)

    st.markdown("---")
    st.markdown(
        "<div class='info-box'>📋 Copy green JSON from canvas above → paste below → Submit.</div>",
        unsafe_allow_html=True,
    )
    manual_json = st.text_area(
        "Paste JSON",
        value=st.session_state.manual_json,
        height=80,
        placeholder='[{"cls":0,"x1":50,"y1":30,"x2":200,"y2":180}]',
        key="json_paste",
    )
    st.session_state.manual_json = manual_json

    # Manual form fallback
    with st.expander("🛠️ Manual form (fallback)", expanded=False):
        n_boxes   = st.number_input("Boxes", 1, 20, max(1, len(st.session_state.pred_boxes)), key="nbox")
        form_boxes = []
        for i in range(int(n_boxes)):
            prev = st.session_state.pred_boxes[i] if i < len(st.session_state.pred_boxes) else None
            cols = st.columns([1.5, 1, 1, 1, 1])
            cd   = int(prev[0]) if prev else 0
            x1d  = int(prev[1]) if prev else 0
            y1d  = int(prev[2]) if prev else 0
            x2d  = int(prev[3]) if prev else 100
            y2d  = int(prev[4]) if prev else 100
            with cols[0]: cls = st.selectbox(f"#{i+1}", range(len(CLASS_NAMES)), format_func=lambda x: CLASS_NAMES[x], index=cd, key=f"cls_{i}")
            with cols[1]: x1  = st.number_input("x1", 0, img_w, x1d, key=f"x1_{i}")
            with cols[2]: y1  = st.number_input("y1", 0, img_h, y1d, key=f"y1_{i}")
            with cols[3]: x2  = st.number_input("x2", 0, img_w, x2d, key=f"x2_{i}")
            with cols[4]: y2  = st.number_input("y2", 0, img_h, y2d, key=f"y2_{i}")
            form_boxes.append((cls, x1, y1, x2, y2))
        if form_boxes:
            st.image(draw_boxes_pil(image, form_boxes), caption="Preview", use_container_width=True)

    st.divider()
    st.markdown(
        "<div class='info-box' style='border-color:#ff4040'>🚫 <b>Nothing here?</b> Click below.</div>",
        unsafe_allow_html=True,
    )

    if st.button("🚫 NOTHING HERE — Model is hallucinating! 👊", use_container_width=True):
        split = save_feedback_sample(image, [], st.session_state.image_name, hard_negative=True)
        st.session_state.log.append({
            "file": st.session_state.image_name, "verdict": "incorrect",
            "ts": datetime.now().isoformat(),
            "corrected_classes": ["nothing"], "hard_negative": True, "split": split,
        })
        save_log(st.session_state.log)
        st.session_state.score        = max(0, st.session_state.score - 5)
        st.session_state.edited_boxes = []
        st.session_state.message      = "punish_nothing"
        st.session_state.manual_json  = "[]"
        st.session_state.stage        = "done"
        st.rerun()

    st.markdown("---")
    col_s, col_b = st.columns(2)
    with col_s:
        if st.button("💾 Submit Correction", use_container_width=True, type="primary"):
            corrected = []
            try:
                parsed = json.loads(st.session_state.manual_json)
                if parsed:
                    corrected = [(p["cls"], p["x1"], p["y1"], p["x2"], p["y2"]) for p in parsed]
            except Exception:
                pass
            if not corrected and form_boxes:
                corrected = form_boxes
            if not corrected:
                st.warning("Draw a box or use 🚫.")
            else:
                split = save_feedback_sample(image, corrected, st.session_state.image_name, hard_negative=True)
                st.session_state.log.append({
                    "file": st.session_state.image_name, "verdict": "incorrect",
                    "ts": datetime.now().isoformat(),
                    "corrected_classes": [CLASS_NAMES[c[0]] for c in corrected],
                    "hard_negative": True, "split": split,
                })
                save_log(st.session_state.log)
                st.session_state.score        = max(0, st.session_state.score - 5)
                st.session_state.edited_boxes = corrected
                st.session_state.message      = "punish"
                st.session_state.manual_json  = "[]"
                st.session_state.stage        = "done"
                st.rerun()
    with col_b:
        if st.button("← Back", use_container_width=True):
            st.session_state.stage = "review"
            st.rerun()
