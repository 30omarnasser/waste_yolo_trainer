"""
app/pages/upload.py
Stage: upload — image, video, or batch dataset.
"""

import os
import tempfile

import cv2
import numpy as np
import streamlit as st

from config.settings import CONF_THRESHOLD, IMG_SIZE
from app.utils.inference import process_video, find_batch_pairs, batch_process_dataset


def render() -> None:
    st.markdown("## 📁 Upload")
    mode_tab, vid_tab, batch_tab = st.tabs(["🖼️ Images", "🎬 Video", "📂 Batch Dataset"])

    with mode_tab:
        _image_upload()

    with vid_tab:
        _video_upload()

    with batch_tab:
        _batch_upload()


# ── Sub-sections ──────────────────────────────────────────────

def _image_upload():
    uploaded = st.file_uploader(
        "Choose images",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="img_up",
    )
    if not uploaded:
        return

    images = []
    names  = []
    for u in uploaded:
        arr = np.frombuffer(u.read(), np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        images.append(img)
        names.append(u.name)

    st.session_state.images      = images
    st.session_state.image_names = names
    st.session_state.current_idx = 0
    st.session_state.input_mode  = "image" if len(uploaded) == 1 else "multi_image"
    st.session_state.stage       = "predict"
    st.rerun()


def _video_upload():
    uploaded = st.file_uploader(
        "Choose video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="vid_up",
    )
    if not uploaded:
        return

    suffix = "." + uploaded.name.rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    out_path = tmp_path.replace(suffix, "_annotated.mp4")
    st.info(f"🎬 Processing **{uploaded.name}**...")

    prog_bar = st.progress(0)
    status   = st.empty()

    def _progress(idx, total):
        prog_bar.progress(min(int((idx + 1) / max(total, 1) * 100), 100))
        status.caption(f"Frame {idx + 1}/{total}")

    with st.spinner("Running YOLO..."):
        detections, total_frames = process_video(
            st.session_state.model, tmp_path,
            CONF_THRESHOLD, IMG_SIZE, out_path, _progress,
        )

    prog_bar.progress(100)
    status.caption(f"✅ {total_frames} frames · {len(detections)} with detections.")

    st.session_state.input_mode   = "video"
    st.session_state.video_frames = detections
    st.session_state.video_frame_idx = 0
    st.session_state.image_name   = uploaded.name

    if os.path.exists(out_path):
        with open(out_path, "rb") as vf:
            vid_bytes = vf.read()
        st.success("🎥 Done!")
        st.video(vid_bytes)
        st.download_button(
            "⬇️ Download Annotated", data=vid_bytes,
            file_name=f"annotated_{uploaded.name}", mime="video/mp4",
            use_container_width=True,
        )

    try:
        os.remove(tmp_path)
    except Exception:
        pass

    if detections:
        st.divider()
        st.markdown(f"### {len(detections)} frames to review")
        if st.button("▶️ Start Reviewing", use_container_width=True):
            _, frm, bxs = detections[0]
            st.session_state.video_frame_idx = 0
            st.session_state.image           = frm
            st.session_state.pred_boxes      = bxs
            st.session_state.edited_boxes    = [(b[0], b[1], b[2], b[3], b[4]) for b in bxs]
            st.session_state.stage           = "video_review"
            st.rerun()
    else:
        st.warning("No objects detected.")


def _batch_upload():
    st.markdown("### 📂 Batch Process Labeled Dataset")
    st.markdown(
        "<div class='info-box'>"
        "Point to a folder with <b>images + YOLO .txt label files</b>.<br>"
        "The model auto-compares predictions to your labels → sorts into "
        "<b style='color:#2fff7e'>correct/</b> and <b style='color:#ff4040'>incorrect/</b> folders."
        "</div>",
        unsafe_allow_html=True,
    )

    batch_dir = st.text_input(
        "📁 Dataset folder path",
        placeholder="C:/Users/pc/Downloads/my_labeled_dataset",
        key="batch_dir_input",
    )

    col_iou, col_conf = st.columns(2)
    with col_iou:
        batch_iou = st.slider("IoU threshold", 0.1, 0.9, 0.45, 0.05, key="batch_iou")
    with col_conf:
        batch_conf = st.slider("Confidence threshold", 0.1, 1.0, 0.5, 0.05, key="batch_conf2")

    if not batch_dir:
        return

    if not os.path.isdir(batch_dir):
        st.error("❌ Folder not found. Check the path.")
        return

    pairs = find_batch_pairs(batch_dir)
    if not pairs:
        st.warning("No pairs found. Paste the ROOT folder or images/ folder.")
        return

    st.markdown(
        f"<div class='info-box' style='border-color:#2fff7e'>"
        f"✅ Found <b>{len(pairs)}</b> labeled image(s) ready to process."
        f"</div>",
        unsafe_allow_html=True,
    )

    if st.button("🚀 Start Batch Processing", use_container_width=True, type="primary", key="batch_run_btn"):
        prog   = st.progress(0)
        status = st.empty()

        def _prog(idx, total):
            prog.progress(min(int((idx + 1) / max(total, 1) * 100), 100))
            status.caption(f"Processing {idx + 1} / {total}...")

        with st.spinner("Running model on your dataset..."):
            result = batch_process_dataset(
                batch_dir, st.session_state.model,
                batch_conf, batch_iou, st.session_state, _prog,
            )

        prog.progress(100)
        if result is None:
            st.error("❌ No pairs found.")
        else:
            st.session_state.batch_summary = result
            st.session_state.stage         = "batch_report"
            st.rerun()
