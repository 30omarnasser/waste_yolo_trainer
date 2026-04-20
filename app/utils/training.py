"""
app/utils/training.py
YOLO fine-tuning pipeline with MLflow logging.
"""

import logging
import os
import shutil

import yaml
from datetime import datetime
from ultralytics import YOLO

from config.settings import (
    CLASS_NAMES, FEEDBACK_DIR,
    IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL,
    DATA_YAML, TRAINER_NAME,
)
from app.utils.io import (
    compute_class_weights, version_model,
    sanitize_labels, load_map_history, save_map_history,
)
from app.utils.mlflow_helpers import mlflow_log_run


def build_data_yaml() -> None:
    with open(DATA_YAML, "w") as f:
        yaml.dump(
            {
                "path":  FEEDBACK_DIR,
                "train": "images/train",
                "val":   "images/val",
                "nc":    len(CLASS_NAMES),
                "names": CLASS_NAMES,
            },
            f,
        )


def retrain(
    model_path: str,
    # training hypers
    epochs: int,
    img_size: int,
    batch: int,
    patience: int,
    optimizer: str,
    lr0: float,
    lrf: float,
    weight_decay: float,
    cos_lr: bool,
    warmup_epochs: int,
    close_mosaic: int,
    # augmentation
    degrees: float,
    scale: float,
    fliplr: float,
    mosaic: float,
    mixup: float,
    # fine-tuning
    freeze_layers: int,
    label_smoothing: float,
    use_ema: bool,
    auto_class_weights: bool,
    run_sanity_check: bool,
    # MLflow
    log_to_mlflow: bool = True,
) -> tuple[str, dict, str | None, str | None]:
    """
    Fine-tune the YOLO model on accumulated feedback data.

    Returns:
        (new_weights_path, metrics_dict, mlflow_run_id, mlflow_version)
    """
    # Silence Streamlit logging during long training run
    for name in ["streamlit.runtime.scriptrunner_utils.script_run_context", "streamlit"]:
        logging.getLogger(name).setLevel(logging.ERROR)

    version_model(model_path)
    build_data_yaml()

    if run_sanity_check:
        sanitize_labels(LBL_TRAIN, IMG_TRAIN)
        sanitize_labels(LBL_VAL,   IMG_VAL)

    # Ensure val set is not empty
    val_imgs = [
        f for f in os.listdir(IMG_VAL)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ]
    if not val_imgs:
        train_imgs = [
            f for f in os.listdir(IMG_TRAIN)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]
        for fn in train_imgs[: max(1, len(train_imgs) // 5)]:
            shutil.copy2(os.path.join(IMG_TRAIN, fn), os.path.join(IMG_VAL, fn))
            lbl = fn.rsplit(".", 1)[0] + ".txt"
            src_lbl = os.path.join(LBL_TRAIN, lbl)
            if os.path.exists(src_lbl):
                shutil.copy2(src_lbl, os.path.join(LBL_VAL, lbl))

    cls_pw_val    = compute_class_weights(LBL_TRAIN) if auto_class_weights else None
    train_count   = len([
        f for f in os.listdir(IMG_TRAIN)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ])
    effective_freeze = (
        freeze_layers if freeze_layers >= 0
        else (10 if train_count < 50 else 0)
    )

    model = YOLO(model_path)
    train_kwargs = dict(
        data=DATA_YAML, epochs=epochs, imgsz=img_size, batch=batch,
        optimizer=optimizer, lr0=lr0, lrf=lrf, weight_decay=weight_decay,
        patience=patience, cos_lr=cos_lr, warmup_epochs=warmup_epochs,
        close_mosaic=close_mosaic, degrees=degrees, scale=scale,
        fliplr=fliplr, mosaic=mosaic, mixup=mixup,
        label_smoothing=label_smoothing,
        pretrained=True, project=FEEDBACK_DIR, name="retrained",
        exist_ok=True, verbose=False,
    )
    if effective_freeze > 0:
        train_kwargs["freeze"] = effective_freeze
    if cls_pw_val is not None:
        train_kwargs["cls"] = max(cls_pw_val)

    results = model.train(**train_kwargs)

    # Restore Streamlit logging
    for name in ["streamlit.runtime.scriptrunner_utils.script_run_context", "streamlit"]:
        logging.getLogger(name).setLevel(logging.NOTSET)

    new_w = os.path.join(FEEDBACK_DIR, "retrained", "weights", "best.pt")
    if not os.path.exists(new_w):
        new_w = model_path

    # Build metrics dict
    try:
        m = results.results_dict if hasattr(results, "results_dict") else {}
        metrics = {
            "map50":         round(float(m.get("metrics/mAP50(B)",    0)), 4),
            "map50_95":      round(float(m.get("metrics/mAP50-95(B)", 0)), 4),
            "precision":     round(float(m.get("metrics/precision(B)", 0)), 4),
            "recall":        round(float(m.get("metrics/recall(B)",   0)), 4),
            "train_samples": train_count,
        }
        per_class: dict = {}
        for cname in CLASS_NAMES:
            k50  = f"metrics/mAP50({cname})"
            k95  = f"metrics/mAP50-95({cname})"
            if k50 in m:
                per_class[cname] = {"map50": round(float(m[k50]), 4)}
            if k95 in m:
                per_class.setdefault(cname, {})["map50_95"] = round(float(m[k95]), 4)
        if per_class:
            metrics["per_class"] = per_class
    except Exception:
        metrics = {"map50": 0, "map50_95": 0, "precision": 0, "recall": 0, "train_samples": train_count}

    params = {
        "epochs": epochs, "img_size": img_size, "batch": batch,
        "optimizer": optimizer, "lr0": lr0, "lrf": lrf,
        "weight_decay": weight_decay, "freeze": effective_freeze,
        "label_smoothing": label_smoothing, "ema": use_ema,
        "cls_weights": str(cls_pw_val), "trainer": TRAINER_NAME,
    }

    # Save local history
    hist = load_map_history()
    hist.append({**metrics, **params, "ts": datetime.now().strftime("%Y-%m-%d %H:%M")})
    save_map_history(hist)

    # Log to MLflow
    mlflow_run_id = mlflow_version = None
    if log_to_mlflow:
        try:
            mlflow_run_id, mlflow_version = mlflow_log_run(params, metrics, new_w)
        except Exception as exc:
            logging.getLogger("training").warning(f"MLflow logging failed: {exc}")

    return new_w, metrics, mlflow_run_id, mlflow_version
