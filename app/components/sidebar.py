"""
app/components/sidebar.py
Full sidebar: MLflow panel, model switcher, retrain controls, mAP chart, stats.
"""

import os
import streamlit as st
from ultralytics import YOLO

from config.settings import (
    MODEL_PATH, MLFLOW_TRACKING_URI, MLFLOW_MODEL_NAME,
    TRAINER_NAME, CLASS_NAMES, CLASS_COLORS,
    IMG_TRAIN, IMG_VAL, LBL_TRAIN, VER_DIR,
    RETRAIN_EPOCHS, IMG_SIZE,
)
from app.utils.io import (
    count_classes_in_labels, check_class_imbalance,
    load_map_history, list_versions, find_duplicate_images,
    remove_duplicates, save_log,
)
from app.utils.mlflow_helpers import (
    mlflow_available, mlflow_list_runs, mlflow_list_model_versions,
    mlflow_set_production, mlflow_get_production_model_path,
)
from app.utils.training import retrain
from app.model_loader import reload_model


def render_sidebar() -> None:
    with st.sidebar:
        _mlflow_panel()
        st.markdown("---")
        _model_switcher()
        st.markdown("---")
        _retrain_panel()
        st.markdown("---")
        _map_history_chart()
        st.markdown("---")
        _duplicates_panel()
        st.markdown("---")
        _clear_panel()
        st.markdown("---")
        _stats_panel()


# ─────────────────────────────────────────────────────────────
# Sub-panels
# ─────────────────────────────────────────────────────────────

def _mlflow_panel():
    st.markdown("## 🔗 MLflow")
    ok          = st.session_state.mlflow_ok
    border_col  = "#4a9eff" if ok else "#ff4040"
    status_text = "🟢 Connected" if ok else "🔴 Offline"
    st.markdown(
        f"<div class='mlflow-box' style='border-color:{border_col}'>"
        f"<b style='color:{border_col}'>{status_text}</b><br>"
        f"<span style='color:#aaa;font-size:11px'>{MLFLOW_TRACKING_URI}</span><br>"
        f"<span style='color:#555;font-size:10px'>Trainer: {TRAINER_NAME}  ·  Model: {MLFLOW_MODEL_NAME}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )
    if st.button("🔄 Re-check MLflow", use_container_width=True):
        st.session_state.mlflow_ok = mlflow_available()
        st.rerun()

    if not ok:
        return

    with st.expander("📋 Recent Experiments", expanded=False):
        runs = mlflow_list_runs()
        if runs:
            for r in runs:
                tc = "#2fff7e" if r["trainer"] == TRAINER_NAME else "#64b5f6"
                st.markdown(
                    f"<div class='run-row'>"
                    f"<b style='color:{tc}'>{r['trainer']}</b>"
                    f"<span style='color:#aaa'>{r['ts']}</span>"
                    f"<span style='color:#2fff7e'>mAP:{r['map50']:.3f}</span>"
                    f"<span style='color:#aaa;font-size:10px'>{r['run_id']}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No runs yet")

    with st.expander("🏷️ Model Registry", expanded=False):
        versions = mlflow_list_model_versions()
        if versions:
            for v in versions:
                sc = "stage-prod" if v["stage"] == "Production" else (
                    "stage-staging" if v["stage"] == "Staging" else "stage-arch"
                )
                st.markdown(
                    f"<div class='run-row'>"
                    f"<b>v{v['version']}</b>"
                    f"<span class='{sc}'>{v['stage']}</span>"
                    f"<span style='color:#aaa'>{v['created']}</span>"
                    f"<span style='color:#555;font-size:10px'>{v['run_id']}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            last_ver = st.session_state.get("last_mlflow_ver")
            if last_ver:
                if st.button(f"⭐ Promote v{last_ver} → Production", use_container_width=True):
                    ok2 = mlflow_set_production(st.session_state.last_run_id, last_ver)
                    if ok2:
                        st.success(f"✅ v{last_ver} is now Production!")
                    else:
                        st.error("❌ Promotion failed")
                    st.rerun()
        else:
            st.info("No registered models yet")

    if st.button("⬇️ Pull Production Model from MLflow", use_container_width=True):
        with st.spinner("Downloading..."):
            prod_path = mlflow_get_production_model_path()
        if prod_path and os.path.exists(prod_path):
            reload_model(prod_path)
            st.session_state.model_is_retrained = True
            st.success("✅ Production model loaded!")
            st.rerun()
        else:
            st.warning("No Production model found in registry yet.")

    st.markdown(
        f"<div class='info-box' style='font-size:11px'>"
        f"🌐 Open MLflow UI:<br>"
        f"<a href='{MLFLOW_TRACKING_URI}' target='_blank' style='color:#4a9eff'>"
        f"{MLFLOW_TRACKING_URI}</a></div>",
        unsafe_allow_html=True,
    )


def _model_switcher():
    st.markdown("## 🔄 Switch Model")
    new_path = st.text_input(
        "Model path (.pt)",
        value=st.session_state.get("model_path", MODEL_PATH),
        key="model_path_input",
    )
    if st.button("📂 Load This Model", use_container_width=True):
        npi = new_path.strip()
        if not npi:
            st.warning("Enter a path.")
        elif not os.path.exists(npi):
            st.error(f"❌ Not found: {npi}")
        elif not npi.endswith(".pt"):
            st.error("❌ Must be .pt file.")
        else:
            try:
                with st.spinner("Loading..."):
                    reload_model(npi)
                    st.session_state.model_is_retrained = "retrained" in npi.replace("\\", "/")
                st.success("✅ Loaded!")
                st.rerun()
            except Exception as exc:
                st.error(f"❌ {exc}")

    # ── Local version list ────────────────────────────────────
    try:
        local_versions = (
            [os.path.join(VER_DIR, f) for f in os.listdir(VER_DIR) if f.endswith(".pt")]
            if VER_DIR and os.path.exists(VER_DIR)
            else []
        )
    except Exception:
        local_versions = []

    if not local_versions:
        st.info("No local model versions found.")
    else:
        st.markdown("**📁 Local versions:**")
        active_path = st.session_state.get("model_path", "")

        for i, vp in enumerate(local_versions[:10]):
            vname     = os.path.basename(vp)
            is_active = os.path.normpath(vp) == os.path.normpath(active_path)
            active_tag = " 🟢" if is_active else ""

            col_load, col_del = st.columns([3, 1])

            with col_load:
                if st.button(
                    f"⏪ {vname}{active_tag}",
                    use_container_width=True,
                    key=f"ver_load_{i}",
                ):
                    try:
                        reload_model(vp)
                        st.session_state.model_path         = vp
                        st.session_state.model_is_retrained = True
                        st.success(f"Loaded {vname}")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to load: {e}")

            with col_del:
                if is_active:
                    st.markdown(
                        "<div style='padding:6px 0;text-align:center;"
                        "color:#555;font-size:11px'>active</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    if st.button("🗑️", use_container_width=True, key=f"ver_del_{i}"):
                        st.session_state[f"confirm_del_{i}"] = True

            if st.session_state.get(f"confirm_del_{i}", False):
                st.warning(f"Delete **{vname}**?")
                dy, dn = st.columns(2)
                with dy:
                    if st.button("✅ Yes", key=f"ver_delyes_{i}"):
                        try:
                            os.remove(vp)
                            st.success(f"🗑️ Deleted {vname}")
                        except Exception as e:
                            st.error(f"Delete failed: {e}")
                        finally:
                            st.session_state.pop(f"confirm_del_{i}", None)
                            st.rerun()
                with dn:
                    if st.button("❌ No", key=f"ver_delno_{i}"):
                        st.session_state.pop(f"confirm_del_{i}", None)
                        st.rerun()

        # ── Delete all old versions ───────────────────────────
        st.markdown("---")
        old_versions = [
            vp for vp in local_versions
            if os.path.normpath(vp) != os.path.normpath(active_path)
        ]
        if old_versions:
            if not st.session_state.get("confirm_del_all_ver", False):
                if st.button(
                    f"🗑️ Delete All Old Versions ({len(old_versions)})",
                    use_container_width=True,
                    key="del_all_old_btn",
                ):
                    st.session_state.confirm_del_all_ver = True
                    st.rerun()
            else:
                st.warning(f"Delete all {len(old_versions)} old version(s)?")
                da1, da2 = st.columns(2)
                with da1:
                    if st.button("✅ Yes, delete all", key="del_all_yes"):
                        removed = 0
                        for vp in old_versions:
                            try:
                                os.remove(vp)
                                removed += 1
                            except Exception:
                                pass
                        st.session_state.confirm_del_all_ver = False
                        st.success(f"🗑️ Deleted {removed} version(s)!")
                        st.rerun()
                with da2:
                    if st.button("❌ Cancel", key="del_all_no"):
                        st.session_state.confirm_del_all_ver = False
                        st.rerun()

    # ── Active model badge ────────────────────────────────────
    is_ret = st.session_state.get("model_is_retrained", False)
    mc     = "#2fff7e" if is_ret else "#555"
    ml     = "🟢 RETRAINED" if is_ret else "⚪ Original"
    st.markdown(
        f"<div class='info-box' style='border-color:{mc};margin-top:8px;'>"
        f"<b style='color:{mc}'>{ml}</b><br>"
        f"<span style='color:#555;font-size:10px;word-break:break-all'>"
        f"{st.session_state.get('model_path', MODEL_PATH)}</span></div>",
        unsafe_allow_html=True,
    )


def _retrain_panel():
    st.markdown("## 🔁 Retrain Model")
    tc = len([f for f in os.listdir(IMG_TRAIN) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))])
    vc = len([f for f in os.listdir(IMG_VAL)   if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))])
    st.markdown(
        f"<div class='info-box'>Train:<b>{tc}</b> &nbsp;|&nbsp; Val:<b>{vc}</b><br>"
        f"<span style='color:#555;font-size:11px'>Need: 10+ train, 3+ val</span></div>",
        unsafe_allow_html=True,
    )

    cls_counts = count_classes_in_labels(LBL_TRAIN)
    imb_warn   = check_class_imbalance(cls_counts)
    cls_total  = sum(cls_counts.values())

    if imb_warn:
        cls_str = "  ".join([f"<b>{CLASS_NAMES[i]}</b>:{cls_counts[i]}" for i in range(len(CLASS_NAMES))])
        st.markdown(f"<div class='warn-box'>{imb_warn}<br>{cls_str}</div>", unsafe_allow_html=True)
    elif cls_total > 0:
        cls_str = "  ".join([
            f"<b style='color:{CLASS_COLORS[i]}'>{CLASS_NAMES[i]}</b>:{cls_counts[i]}"
            for i in range(len(CLASS_NAMES))
        ])
        st.markdown(
            f"<div class='info-box' style='border-color:#2fff7e'>✅ Balanced<br>{cls_str}</div>",
            unsafe_allow_html=True,
        )

    # Defaults
    t_epochs    = RETRAIN_EPOCHS; t_imgsize   = IMG_SIZE
    t_batch     = 4;              t_patience  = 10
    t_optimizer = "AdamW";        t_lr0       = 0.001
    t_lrf       = 0.01;           t_wd        = 0.0005
    t_cos_lr    = True;           t_warmup    = 3
    t_close_mos = 10;             t_degrees   = 10
    t_scale     = 0.5;            t_fliplr    = 0.5
    t_mosaic    = 1.0;            t_mixup     = 0.1
    t_freeze    = -1;             t_label_smooth = 0.05
    t_ema       = True;           t_cls_w     = True
    t_sanity    = True;           t_log_mlflow = True
    t_promote   = False

    with st.expander("⚙️ Training parameters", expanded=False):
        t_epochs    = st.slider("Epochs", 5, 200, t_epochs)
        t_imgsize   = st.select_slider("Image size", options=[320, 416, 512, 640, 768, 960, 1280], value=t_imgsize)
        t_batch     = st.select_slider("Batch size", options=[2, 4, 8, 16], value=t_batch)
        t_patience  = st.slider("Early stop patience", 3, 50, t_patience)
        t_optimizer = st.selectbox("Optimizer", ["AdamW", "Adam", "SGD"], index=0)
        t_lr0       = st.number_input("Initial LR", 0.0001, 0.1, t_lr0, format="%.4f")
        t_lrf       = st.number_input("Final LR ratio", 0.001, 0.1, t_lrf, format="%.3f")
        t_wd        = st.number_input("Weight decay", 0.0, 0.01, t_wd, format="%.4f")
        t_cos_lr    = st.checkbox("Cosine LR", value=t_cos_lr)
        t_warmup    = st.slider("Warmup epochs", 0, 10, t_warmup)
        t_close_mos = st.slider("Close mosaic (last N)", 0, 20, t_close_mos)
        st.markdown("**Augmentation**")
        t_degrees = st.slider("Rotation", 0, 45, t_degrees)
        t_scale   = st.slider("Scale", 0.1, 0.9, t_scale)
        t_fliplr  = st.slider("Flip LR", 0.0, 1.0, t_fliplr)
        t_mosaic  = st.slider("Mosaic", 0.0, 1.0, t_mosaic)
        t_mixup   = st.slider("Mixup", 0.0, 0.5, t_mixup)
        st.markdown("**Fine-tuning**")
        t_freeze = st.select_slider(
            "Freeze backbone", options=[-1, 0, 5, 10, 15, 20], value=t_freeze,
            format_func=lambda x: "Auto" if x == -1 else ("None" if x == 0 else str(x)),
        )
        t_label_smooth = st.slider("Label smoothing", 0.0, 0.2, t_label_smooth)
        t_ema          = st.checkbox("EMA weight averaging", value=t_ema)
        t_cls_w        = st.checkbox("Auto class weights", value=t_cls_w)
        t_sanity       = st.checkbox("Dataset sanity check", value=t_sanity)
        st.markdown("**MLflow**")
        t_log_mlflow = st.checkbox("Log run to MLflow", value=t_log_mlflow)
        t_promote    = st.checkbox("Auto-promote if best mAP", value=t_promote)

    if st.button("🚀 Retrain Now", use_container_width=True):
        if tc < 1:
            st.warning("No training samples yet!")
        else:
            with st.spinner("Training... ☕ check terminal"):
                new_w, metrics, run_id, mlf_ver = retrain(
                    st.session_state.model_path,
                    t_epochs, t_imgsize, t_batch, t_patience,
                    t_optimizer, t_lr0, t_lrf, t_wd,
                    t_cos_lr, t_warmup, t_close_mos,
                    t_degrees, t_scale, t_fliplr, t_mosaic, t_mixup,
                    t_freeze, t_label_smooth, t_ema, t_cls_w, t_sanity,
                    log_to_mlflow=(t_log_mlflow and st.session_state.mlflow_ok),
                )
                reload_model(new_w)
                st.session_state.model_is_retrained = True
                st.session_state.prev_map50         = st.session_state.last_map50
                st.session_state.last_map50         = metrics.get("map50", 0)
                st.session_state.last_run_id        = run_id
                st.session_state.last_mlflow_ver    = mlf_ver

                if t_promote and mlf_ver and st.session_state.mlflow_ok:
                    hist      = load_map_history()
                    prev_best = max((h.get("map50", 0) for h in hist[:-1]), default=0)
                    if metrics.get("map50", 0) > prev_best:
                        mlflow_set_production(run_id, mlf_ver)
                        st.success(f"⭐ Auto-promoted v{mlf_ver} to Production!")

                if run_id:
                    st.success(f"✅ Done! MLflow run: {run_id[:8]}  |  Model v{mlf_ver}")
                else:
                    st.success("✅ Model updated! (MLflow offline — saved locally)")
            st.rerun()


def _map_history_chart():
    st.markdown("## 📈 mAP History")
    hist = load_map_history()
    if not hist:
        st.info("No history yet")
        return

    try:
        import matplotlib
        import matplotlib.pyplot as plt
        matplotlib.use("Agg")
        fig, ax = plt.subplots(figsize=(3, 2))
        fig.patch.set_facecolor("#0d0d0d")
        ax.set_facecolor("#111")
        xs = list(range(1, len(hist) + 1))
        ax.plot(xs, [h["map50"]    for h in hist], "o-", color="#2fff7e", label="mAP50",    linewidth=1.5, markersize=4)
        ax.plot(xs, [h["map50_95"] for h in hist], "o-", color="#64b5f6", label="mAP50-95", linewidth=1.5, markersize=4)
        ax.set_xlabel("Retrain #", color="#aaa", fontsize=7)
        ax.tick_params(colors="#aaa", labelsize=6)
        for sp in ax.spines.values():
            sp.set_edgecolor("#333")
        ax.legend(fontsize=6, facecolor="#1a1a1a", labelcolor="#e8e8e0")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        last = hist[-1]
        c1, c2 = st.columns(2)
        c1.metric("mAP50",     f"{last['map50']:.3f}")
        c2.metric("mAP50-95",  f"{last['map50_95']:.3f}")
        c1.metric("Precision", f"{last['precision']:.3f}")
        c2.metric("Recall",    f"{last['recall']:.3f}")

        if last.get("per_class"):
            st.markdown("**Per-class mAP50:**")
            pc_cols = st.columns(len(CLASS_NAMES))
            for ci, cname in enumerate(CLASS_NAMES):
                pc  = last["per_class"].get(cname, {})
                val = pc.get("map50", 0)
                col = CLASS_COLORS.get(ci, "#ffffff")
                pc_cols[ci].markdown(
                    f"<div style='background:{col}22;border-left:3px solid {col};"
                    f"padding:6px 8px;border-radius:4px;font-size:11px;'>"
                    f"<b style='color:{col}'>{cname}</b><br>{val:.3f}</div>",
                    unsafe_allow_html=True,
                )
    except Exception:
        for h in hist[-3:]:
            st.markdown(
                f"<div class='info-box'>{h['ts']} mAP50:<b>{h['map50']}</b></div>",
                unsafe_allow_html=True,
            )


def _duplicates_panel():
    st.markdown("## 🔍 Duplicates")
    dg, dc = find_duplicate_images(IMG_TRAIN)
    ti = len([f for f in os.listdir(IMG_TRAIN) if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))])
    if dc == 0:
        st.markdown(
            f"<div class='info-box' style='border-color:#2fff7e'>✅ None · {ti} unique</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='info-box' style='border-color:#ffcc00'>⚠️ {dc} dupes in {len(dg)} groups<br>"
            f"{ti}→{ti-dc} after removal</div>",
            unsafe_allow_html=True,
        )
        if "confirm_dedup" not in st.session_state:
            st.session_state.confirm_dedup = False
        if not st.session_state.confirm_dedup:
            if st.button("🧹 Remove Dupes", use_container_width=True):
                st.session_state.confirm_dedup = True
                st.rerun()
        else:
            st.warning(f"Remove {dc}?")
            dd1, dd2 = st.columns(2)
            with dd1:
                if st.button("✅ Yes", use_container_width=True, key="dedup_yes"):
                    st.session_state.confirm_dedup = False
                    st.success(f"🧹 {remove_duplicates(dg)} removed!")
                    st.rerun()
            with dd2:
                if st.button("❌ No", use_container_width=True, key="dedup_no"):
                    st.session_state.confirm_dedup = False
                    st.rerun()


def _clear_panel():
    st.markdown("## 🗑️ Clear Feedback")
    st.markdown(
        "<div class='info-box' style='border-color:#ff4040;'>⚠️ Deletes <b>all</b> images/labels/log.</div>",
        unsafe_allow_html=True,
    )
    if "confirm_clear" not in st.session_state:
        st.session_state.confirm_clear = False
    if not st.session_state.confirm_clear:
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.confirm_clear = True
            st.rerun()
    else:
        st.warning("Cannot undo!")
        cy, cn = st.columns(2)
        with cy:
            if st.button("✅ Yes", use_container_width=True, key="clear_yes"):
                from config.settings import LBL_VAL
                for folder in [IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL]:
                    for f in os.listdir(folder):
                        os.remove(os.path.join(folder, f))
                st.session_state.log = []
                save_log([])
                st.session_state.confirm_clear = False
                st.success("✅ Done!")
                st.rerun()
        with cn:
            if st.button("❌ Cancel", use_container_width=True, key="clear_no"):
                st.session_state.confirm_clear = False
                st.rerun()


def _stats_panel():
    st.markdown("## 📊 Stats")
    log = st.session_state.log
    if not log:
        st.info("No feedback yet")
        return
    correct   = sum(1 for l in log if l["verdict"] == "correct")
    incorrect = len(log) - correct
    st.metric("✅ Correct",   correct)
    st.metric("❌ Incorrect", incorrect)
    st.metric("🎯 Accuracy",  f"{correct / len(log) * 100:.1f}%")
    hn = sum(1 for l in log if l.get("hard_negative"))
    if hn:
        st.metric("🔥 Hard Negatives", hn)