"""
app/components/header.py
Top-of-page header: title, model badge, mAP summary, MLflow status.
"""

import os
import streamlit as st

from config.settings import MODEL_PATH, MLFLOW_TRACKING_URI, TRAINER_NAME
from app.utils.io import count_classes_in_labels
from config.settings import LBL_TRAIN


def render_header() -> None:
    h1, h2 = st.columns([3, 1])

    with h1:
        st.markdown("# 🗑️ WASTE YOLO TRAINER")
        st.caption(f"Trainer: **{TRAINER_NAME}**  ·  Reward correct · Correct wrong · Model learns")

        is_ret = st.session_state.get("model_is_retrained", False)
        mp     = st.session_state.get("model_path", MODEL_PATH)

        if is_ret:
            st.markdown(
                f"<span class='model-badge-new'>🟢 RETRAINED &nbsp;·&nbsp; {os.path.basename(mp)}</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<span class='model-badge-orig'>⚪ ORIGINAL &nbsp;·&nbsp; {os.path.basename(mp)}</span>",
                unsafe_allow_html=True,
            )
        st.caption(f"📂 {os.path.dirname(mp)}")

        last_map  = st.session_state.get("last_map50")
        prev_map  = st.session_state.get("prev_map50")
        if last_map is not None:
            delta = abs(last_map - (prev_map or last_map))
            arrow = f" ({'↑' if prev_map is None or last_map >= prev_map else '↓'}{delta:.3f})" if prev_map is not None else ""
            st.caption(f"🎯 Last mAP50: **{last_map:.3f}**{arrow}")

        if st.session_state.get("mlflow_ok"):
            st.markdown(
                f"<span style='background:#0d1a2b;border:1px solid #4a9eff;color:#4a9eff;"
                f"padding:2px 10px;border-radius:10px;font-size:11px;'>"
                f"🔗 MLflow connected — {MLFLOW_TRACKING_URI}</span>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<span style='background:#1a1500;border:1px solid #ffcc00;color:#ffcc00;"
                f"padding:2px 10px;border-radius:10px;font-size:11px;'>"
                f"⚠️ MLflow offline — runs saved locally only</span>",
                unsafe_allow_html=True,
            )

    with h2:
        st.markdown(
            f"<br><span class='score-chip'>⭐ {st.session_state.get('score', 0)}</span>",
            unsafe_allow_html=True,
        )

        # Safe folder handling
        try:
            if LBL_TRAIN and os.path.exists(LBL_TRAIN):
                fb_count = len([
                    f for f in os.listdir(LBL_TRAIN)
                    if f.endswith(".txt")
                ])
            else:
                fb_count = 0
        except Exception:
            fb_count = 0

        st.caption(f"📦 {fb_count} train samples")