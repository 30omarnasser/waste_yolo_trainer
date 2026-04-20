"""
╔══════════════════════════════════════════════════════════════════════════╗
║   YOLO Active Learning Trainer — Waste Detection  v4.0 (MLflow)        ║
╚══════════════════════════════════════════════════════════════════════════╝

Run:
    streamlit run app.py
"""

import streamlit as st

# ─────────────────────────────────────────────────────────────
# Safe imports (prevents app crash on module errors)
# ─────────────────────────────────────────────────────────────
try:
    from config.settings import PAGE_TITLE, PAGE_ICON, LAYOUT
    from app.state import init_state
    from app.model_loader import load_model_on_startup
    from app.components.header import render_header
    from app.components.sidebar import render_sidebar
    from app.components.styles import inject_styles

    from app.pages import (
        upload, predict, review, edit,
        done, video_review, video_done, batch_report
    )

except Exception as e:
    st.set_page_config(page_title="App Error", layout="centered")
    st.error("❌ Failed to import project modules")
    st.code(str(e))
    st.stop()


# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=PAGE_TITLE,
    page_icon=PAGE_ICON,
    layout=LAYOUT
)


# ─────────────────────────────────────────────────────────────
# Styles
# ─────────────────────────────────────────────────────────────
try:
    inject_styles()
except Exception as e:
    st.warning(f"Styles failed to load: {e}")


# ─────────────────────────────────────────────────────────────
# Session state + model
# ─────────────────────────────────────────────────────────────
try:
    init_state()
except Exception as e:
    st.error("❌ Failed to initialize session state")
    st.code(str(e))
    st.stop()

try:
    load_model_on_startup()
except Exception as e:
    st.warning("⚠️ Model failed to load on startup")
    st.code(str(e))


# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────
try:
    render_header()
    st.divider()
except Exception as e:
    st.warning("⚠️ Header failed to render")
    st.code(str(e))


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
try:
    render_sidebar()
except Exception as e:
    st.error("❌ Sidebar crashed")
    st.code(str(e))


# ─────────────────────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────────────────────
STAGE_MAP = {
    "upload":       upload.render,
    "predict":      predict.render,
    "review":       review.render,
    "edit":         edit.render,
    "done":         done.render,
    "video_review": video_review.render,
    "video_done":   video_done.render,
    "batch_report": batch_report.render,
}

stage = st.session_state.get("stage", "upload")

# fallback safety
if stage not in STAGE_MAP:
    st.warning(f"Unknown stage '{stage}', falling back to upload")
    stage = "upload"

page_fn = STAGE_MAP[stage]


# ─────────────────────────────────────────────────────────────
# Page execution
# ─────────────────────────────────────────────────────────────
try:
    page_fn()
except Exception as e:
    st.error(f"❌ Page '{stage}' crashed")
    st.code(str(e))