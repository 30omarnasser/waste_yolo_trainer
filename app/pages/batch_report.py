"""
app/pages/batch_report.py
Stage: batch_report — summary after batch dataset processing.
"""

import os
import streamlit as st

from config.settings import CLASS_NAMES, CLASS_COLORS, FEEDBACK_DIR, LBL_TRAIN
from app.utils.drawing import draw_gt_and_pred


def render() -> None:
    s = st.session_state.get("batch_summary", {})

    total   = s.get("total",        0)
    correct = s.get("correct",      0)
    wrong   = s.get("wrong",        0)
    no_det  = s.get("no_detection", 0)
    acc     = (correct / total * 100) if total > 0 else 0

    acc_color = "#2fff7e" if acc >= 70 else ("#ffcc00" if acc >= 50 else "#ff4040")
    st.markdown(
        f"<div style='background:#111;border:2px solid {acc_color};border-radius:8px;padding:20px;margin-bottom:16px;'>"
        f"<h2 style='color:{acc_color};margin:0'>📊 Batch Report</h2>"
        f"<p style='color:#aaa;margin:6px 0 0'>{total} images analyzed</p>"
        f"</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("📸 Total",      total)
    m2.metric("✅ Correct",    correct, delta=f"{acc:.1f}%")
    m3.metric("❌ Wrong",      wrong)
    m4.metric("🚫 No detect", no_det)

    st.divider()

    # Per-class breakdown
    st.markdown("### 🏷️ Per-Class Breakdown")
    pc_correct = s.get("per_class_correct", {})
    pc_wrong   = s.get("per_class_wrong",   {})
    cols = st.columns(len(CLASS_NAMES))
    for ci, cname in enumerate(CLASS_NAMES):
        c_ok  = pc_correct.get(ci, 0)
        c_bad = pc_wrong.get(ci, 0)
        c_tot = c_ok + c_bad
        c_acc = (c_ok / c_tot * 100) if c_tot > 0 else 0
        bar_color = CLASS_COLORS.get(ci, "#ffffff")
        bar_w     = int(c_acc)
        cols[ci].markdown(
            f"<div style='background:{bar_color}18;border:1px solid {bar_color};"
            f"border-radius:6px;padding:12px;text-align:center;'>"
            f"<b style='color:{bar_color};font-size:14px'>{cname.upper()}</b><br><br>"
            f"<span style='font-size:22px;color:{bar_color}'>{c_acc:.0f}%</span><br>"
            f"<span style='color:#aaa;font-size:11px'>✅ {c_ok}  ❌ {c_bad}  total {c_tot}</span><br><br>"
            f"<div style='background:#222;border-radius:4px;height:8px;width:100%'>"
            f"<div style='background:{bar_color};width:{bar_w}%;height:8px;border-radius:4px'></div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # Saved locations
    correct_dir   = os.path.join(FEEDBACK_DIR, "correct",   "images")
    incorrect_dir = os.path.join(FEEDBACK_DIR, "incorrect", "images")
    st.markdown("### 📁 Where Files Were Saved")
    fc1, fc2 = st.columns(2)
    with fc1:
        st.markdown(
            f"<div class='info-box' style='border-color:#2fff7e'>"
            f"<b style='color:#2fff7e'>✅ Correct ({correct})</b><br>"
            f"<span style='font-size:11px;color:#aaa'>{correct_dir}</span><br>"
            f"<span style='font-size:11px;color:#555'>Also added to training pool</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with fc2:
        st.markdown(
            f"<div class='info-box' style='border-color:#ff4040'>"
            f"<b style='color:#ff4040'>❌ Wrong ({wrong})</b><br>"
            f"<span style='font-size:11px;color:#aaa'>{incorrect_dir}</span><br>"
            f"<span style='font-size:11px;color:#555'>Saved with GT labels as hard negatives</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

    # Wrong examples preview
    wrong_examples = s.get("wrong_examples", [])
    if wrong_examples:
        st.divider()
        st.markdown("### 🔍 Sample Wrong Predictions")
        st.caption("Red = model prediction  |  Green = correct label (GT)")
        ex_cols = st.columns(min(3, len(wrong_examples)))
        for ei, (img_bgr, pred_boxes, gt_boxes) in enumerate(wrong_examples[:3]):
            pil_img = draw_gt_and_pred(img_bgr, pred_boxes, gt_boxes)
            ex_cols[ei % 3].image(pil_img, use_container_width=True, caption=f"Wrong #{ei + 1}")

    st.divider()

    train_count = len([f for f in os.listdir(LBL_TRAIN) if f.endswith(".txt")])
    st.markdown(
        f"<div class='info-box' style='border-color:#2fff7e'>"
        f"⭐ Score change: <b style='color:#2fff7e'>+{correct * 10}</b> (correct) "
        f"<b style='color:#ff4040'>-{wrong * 5}</b> (wrong) = net "
        f"<b style='color:#ffffff'>{correct * 10 - wrong * 5:+d}</b><br>"
        f"📦 Training pool now has <b>{train_count}</b> samples"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### 🚀 Ready to Retrain?")
    st.markdown(
        f"<div class='warn-box'>"
        f"You now have <b>{train_count}</b> samples in your training pool "
        f"({correct} new correct + {wrong} hard negatives from this batch).<br>"
        f"Retraining now will teach the model from all these examples."
        f"</div>",
        unsafe_allow_html=True,
    )

    rb1, rb2, rb3 = st.columns(3)
    with rb1:
        if st.button("🚀 Retrain Now", use_container_width=True, type="primary"):
            st.session_state.stage         = "upload"
            st.session_state.batch_summary = None
            st.info("👉 Go to the sidebar and click **🚀 Retrain Now**")
            st.rerun()
    with rb2:
        if st.button("📂 Process Another Folder", use_container_width=True):
            st.session_state.stage         = "upload"
            st.session_state.batch_summary = None
            st.rerun()
    with rb3:
        if st.button("🖼️ Back to Normal Mode", use_container_width=True):
            st.session_state.stage         = "upload"
            st.session_state.batch_summary = None
            st.rerun()
