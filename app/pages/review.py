"""
app/pages/review.py
Stage: review — show predictions, collect correct/wrong verdict.
"""

import cv2
import streamlit as st

from config.settings import CLASS_NAMES, CLASS_COLORS
from app.utils.inference import is_uncertain
from app.utils.drawing import draw_boxes_pil
from app.utils.io import save_feedback_sample, save_log


def render() -> None:
    image     = st.session_state.image
    pred_boxes = st.session_state.pred_boxes
    unc       = is_uncertain(pred_boxes)

    st.markdown(f"## 👁️ Review — `{st.session_state.image_name}`")
    if pred_boxes and unc:
        st.markdown("<span class='unc-badge'>⚠️ UNCERTAIN PREDICTION</span>", unsafe_allow_html=True)

    col_img, col_det = st.columns([2, 1])

    with col_img:
        if pred_boxes:
            st.image(draw_boxes_pil(image, pred_boxes), caption="Model Predictions", use_container_width=True)
        else:
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="No objects detected", use_container_width=True)

    with col_det:
        st.markdown("### 🔍 Detections")
        if not pred_boxes:
            st.markdown(
                "<div class='info-box' style='text-align:center;padding:20px;'>"
                "<span style='font-size:2em'>🚫</span><br><b>Nothing Detected</b></div>",
                unsafe_allow_html=True,
            )
        else:
            for i, b in enumerate(pred_boxes):
                ci, x1, y1, x2, y2, conf = b
                cn  = CLASS_NAMES[ci] if ci < len(CLASS_NAMES) else str(ci)
                col = CLASS_COLORS.get(ci, "#ffffff")
                unc_tag = " ⚠️" if 0.35 < conf < 0.70 else ""
                st.markdown(
                    f"<div class='det-card' style='background:{col}22;border-left:4px solid {col};'>"
                    f"<b style='color:{col}'>#{i+1} {cn.upper()}{unc_tag}</b><br>"
                    f"<span style='color:#aaa;font-size:11px'>Conf:{conf:.1%} ({x1},{y1})→({x2},{y2})</span></div>",
                    unsafe_allow_html=True,
                )

    st.divider()
    st.markdown("## 🏆 Correct?")

    if not pred_boxes:
        _no_detection_verdict(image)
    else:
        _has_detection_verdict(image, pred_boxes)

    if st.button("🔄 Upload New Image"):
        st.session_state.stage       = "upload"
        st.session_state.images      = []
        st.session_state.image_names = []
        st.rerun()


def _no_detection_verdict(image):
    st.markdown(
        "<div class='info-box'>🚫 Model detected <b>nothing</b>. Is that correct?</div>",
        unsafe_allow_html=True,
    )
    rc, pc = st.columns(2)
    with rc:
        if st.button("✅ YES — Nothing here 🎁", use_container_width=True):
            split = save_feedback_sample(image, [], st.session_state.image_name)
            st.session_state.log.append({
                "file": st.session_state.image_name, "verdict": "correct",
                "ts": _now(), "note": "no_object", "split": split,
            })
            save_log(st.session_state.log)
            st.session_state.score  += 10
            st.session_state.message = "treat"
            st.session_state.stage   = "done"
            st.rerun()
    with pc:
        if st.button("❌ NO — Missed something 👊", use_container_width=True):
            st.session_state.stage = "edit"
            st.rerun()


def _has_detection_verdict(image, pred_boxes):
    rc, pc = st.columns(2)
    with rc:
        if st.button("✅ CORRECT — Give Treat 🎁", use_container_width=True):
            clean = [(b[0], b[1], b[2], b[3], b[4]) for b in pred_boxes]
            split = save_feedback_sample(image, clean, st.session_state.image_name)
            st.session_state.log.append({
                "file": st.session_state.image_name, "verdict": "correct",
                "ts": _now(), "split": split,
            })
            save_log(st.session_state.log)
            st.session_state.score  += 10
            st.session_state.message = "treat"
            st.session_state.stage   = "done"
            st.rerun()
    with pc:
        if st.button("❌ WRONG — Punish & Correct 👊", use_container_width=True):
            st.session_state.stage = "edit"
            st.rerun()


def _now() -> str:
    from datetime import datetime
    return datetime.now().isoformat()
