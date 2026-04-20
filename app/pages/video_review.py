"""
app/pages/video_review.py
Stage: video_review — review individual detected video frames.
"""

import streamlit as st

from config.settings import CLASS_NAMES, CLASS_COLORS
from app.utils.inference import is_uncertain
from app.utils.drawing import draw_boxes_pil
from app.utils.io import save_feedback_sample, save_log


def render() -> None:
    detections = st.session_state.video_frames
    idx        = st.session_state.video_frame_idx
    total_det  = len(detections)

    if not detections:
        st.warning("No detection frames.")
        if st.button("🔄 Upload New File"):
            st.session_state.stage = "upload"
            st.rerun()
        return

    frame_no, frame_bgr, pred_boxes = detections[idx]
    st.markdown(f"## 🎬 Frame #{frame_no}  ({idx + 1}/{total_det})")
    st.progress((idx + 1) / total_det)

    if is_uncertain(pred_boxes):
        st.markdown("<span class='unc-badge'>⚠️ UNCERTAIN</span>", unsafe_allow_html=True)

    col_img, col_det = st.columns([2, 1])
    with col_img:
        st.image(draw_boxes_pil(frame_bgr, pred_boxes), caption=f"Frame #{frame_no}", use_container_width=True)
    with col_det:
        st.markdown("### 🔍 Detections")
        for i, b in enumerate(pred_boxes):
            ci, x1, y1, x2, y2, conf = b
            cn  = CLASS_NAMES[ci] if ci < len(CLASS_NAMES) else str(ci)
            col = CLASS_COLORS.get(ci, "#ffffff")
            unc = " ⚠️" if 0.35 < conf < 0.70 else ""
            st.markdown(
                f"<div class='det-card' style='background:{col}22;border-left:4px solid {col};'>"
                f"<b style='color:{col}'>#{i+1} {cn.upper()}{unc}</b><br>"
                f"<span style='color:#aaa;font-size:11px'>Conf:{conf:.1%}</span></div>",
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("## 🏆 Correct?")

    rc, pc, sc = st.columns(3)
    with rc:
        if st.button("✅ CORRECT 🎁", use_container_width=True):
            clean = [(b[0], b[1], b[2], b[3], b[4]) for b in pred_boxes]
            split = save_feedback_sample(frame_bgr, clean, f"vframe{frame_no}.jpg")
            st.session_state.log.append({
                "file": f"vframe{frame_no}", "verdict": "correct",
                "ts": _now(), "split": split,
            })
            save_log(st.session_state.log)
            st.session_state.score += 10
            _next_frame(detections, idx)
            st.rerun()

    with pc:
        if st.button("❌ WRONG 👊", use_container_width=True):
            st.session_state.image        = frame_bgr
            st.session_state.pred_boxes   = pred_boxes
            st.session_state.edited_boxes = [(b[0], b[1], b[2], b[3], b[4]) for b in pred_boxes]
            st.session_state.message      = "video_edit"
            st.session_state.stage        = "edit"
            st.rerun()

    with sc:
        if st.button("⏭️ Skip", use_container_width=True):
            _next_frame(detections, idx)
            st.rerun()

    if st.button("🔄 Stop"):
        st.session_state.stage        = "upload"
        st.session_state.video_frames = []
        st.rerun()


def _next_frame(detections, idx):
    nxt = idx + 1
    if nxt < len(detections):
        _, frm, bxs = detections[nxt]
        st.session_state.video_frame_idx = nxt
        st.session_state.image           = frm
        st.session_state.pred_boxes      = bxs
        st.session_state.edited_boxes    = [(b[0], b[1], b[2], b[3], b[4]) for b in bxs]
        st.session_state.stage           = "video_review"
    else:
        st.session_state.stage = "video_done"


def _now() -> str:
    from datetime import datetime
    return datetime.now().isoformat()
