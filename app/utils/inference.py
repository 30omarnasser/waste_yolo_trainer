"""
app/utils/inference.py
YOLO inference helpers: run detection, uncertainty check, IoU, batch eval.
"""

import os
import shutil
from datetime import datetime

import cv2
import numpy as np

from config.settings import (
    CLASS_NAMES, CONF_THRESHOLD, IMG_SIZE,
    IMG_TRAIN, LBL_TRAIN,
    FEEDBACK_DIR,
)
from app.utils.io import read_yolo_label, write_label, save_feedback_sample


# ── Core inference ────────────────────────────────────────────

def run_inference(model, image_bgr, conf: float | None = None) -> list:
    """
    Run YOLO inference on a BGR numpy array.
    Returns list of (cls_id, x1, y1, x2, y2, confidence).
    """
    threshold = conf if conf is not None else CONF_THRESHOLD
    results   = model(image_bgr, imgsz=IMG_SIZE, conf=threshold, verbose=False)
    boxes = []
    for r in results[0].boxes:
        cls_id         = int(r.cls.item())
        conf_val       = float(r.conf.item())
        x1, y1, x2, y2 = [int(v) for v in r.xyxy[0].tolist()]
        boxes.append((cls_id, x1, y1, x2, y2, conf_val))
    return boxes


def is_uncertain(boxes: list, lo: float = 0.35, hi: float = 0.70) -> bool:
    """True if any box has confidence in the uncertain zone."""
    return any(lo < b[5] < hi for b in boxes)


# ── IoU & correctness ─────────────────────────────────────────

def compute_iou(box1: list, box2: list) -> float:
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1    = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2    = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def is_prediction_correct(
    pred_boxes: list,
    gt_boxes: list,
    iou_threshold: float = 0.45,
) -> bool:
    if not gt_boxes and not pred_boxes:
        return True
    if not gt_boxes or not pred_boxes:
        return False
    matched_gt = set()
    for pb in pred_boxes:
        p_cls = pb[0]
        px1, py1, px2, py2 = pb[1], pb[2], pb[3], pb[4]
        for gi, (g_cls, gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            if p_cls != g_cls:
                continue
            if compute_iou([px1, py1, px2, py2], [gx1, gy1, gx2, gy2]) >= iou_threshold:
                matched_gt.add(gi)
                break
    return len(matched_gt) == len(gt_boxes)


# ── Video processing ──────────────────────────────────────────

def process_video(
    model,
    video_path: str,
    conf_threshold: float,
    img_size: int,
    output_path: str,
    progress_cb=None,
) -> tuple[list, int]:
    """
    Run YOLO on every frame of a video, write annotated output.
    Returns (detections, total_frame_count).
    detections = list of (frame_idx, frame_bgr, boxes).
    """
    cap   = cv2.VideoCapture(video_path)
    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    detections  = []
    frame_idx   = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        res = model(frame, imgsz=img_size, conf=conf_threshold, verbose=False)
        boxes = []
        for r in res[0].boxes:
            ci       = int(r.cls.item())
            cv_val   = float(r.conf.item())
            x1, y1, x2, y2 = [int(v) for v in r.xyxy[0].tolist()]
            boxes.append((ci, x1, y1, x2, y2, cv_val))
        writer.write(res[0].plot())
        if boxes:
            detections.append((frame_idx, frame.copy(), boxes))
        if progress_cb:
            progress_cb(frame_idx, total)
        frame_idx += 1

    cap.release()
    writer.release()
    return detections, total


# ── Batch dataset processing ──────────────────────────────────

def find_batch_pairs(dataset_dir: str) -> list[tuple[str, str]]:
    """
    Auto-discover (image_path, label_path) pairs in a dataset folder.
    Supports multiple common YOLO dataset layouts.
    """
    IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    pairs    = []

    def _search(img_dir, lbl_dir):
        if not os.path.isdir(img_dir):
            return
        for fn in sorted(os.listdir(img_dir)):
            if os.path.splitext(fn)[1].lower() not in IMG_EXTS:
                continue
            img_path = os.path.join(img_dir, fn)
            lbl_path = os.path.join(lbl_dir, fn.rsplit(".", 1)[0] + ".txt")
            if os.path.exists(lbl_path):
                pairs.append((img_path, lbl_path))

    # Layout A: dataset_dir/images/ + dataset_dir/labels/
    img_sub = os.path.join(dataset_dir, "images")
    lbl_sub = os.path.join(dataset_dir, "labels")
    if os.path.isdir(img_sub) and os.path.isdir(lbl_sub):
        _search(img_sub, lbl_sub)
        return pairs

    # Layout B: dataset_dir IS images/, sibling labels/ exists
    parent      = os.path.dirname(dataset_dir)
    sibling_lbl = os.path.join(parent, "labels")
    if os.path.basename(dataset_dir).lower() == "images" and os.path.isdir(sibling_lbl):
        _search(dataset_dir, sibling_lbl)
        return pairs

    # Layout C: dataset_dir/split/images + labels
    for split in ("train", "valid", "val", "test"):
        img_d = os.path.join(dataset_dir, split, "images")
        lbl_d = os.path.join(dataset_dir, split, "labels")
        if os.path.isdir(img_d) and os.path.isdir(lbl_d):
            _search(img_d, lbl_d)
    if pairs:
        return pairs

    # Layout D: flat — labels alongside images
    for root, _, files in os.walk(dataset_dir):
        for fn in sorted(files):
            if os.path.splitext(fn)[1].lower() not in IMG_EXTS:
                continue
            img_path = os.path.join(root, fn)
            lbl_path = os.path.join(root, fn.rsplit(".", 1)[0] + ".txt")
            if os.path.exists(lbl_path):
                pairs.append((img_path, lbl_path))

    return pairs


def batch_process_dataset(
    dataset_dir: str,
    model,
    conf_threshold: float,
    iou_threshold: float,
    session_state,
    progress_cb=None,
) -> dict | None:
    """
    Compare model predictions against ground-truth labels for a whole folder.
    Sorts images into correct/incorrect sub-folders and appends to training pool.
    Returns summary dict or None if no pairs found.
    """
    pairs = find_batch_pairs(dataset_dir)
    if not pairs:
        return None

    correct_img_dir   = os.path.join(FEEDBACK_DIR, "correct",   "images")
    correct_lbl_dir   = os.path.join(FEEDBACK_DIR, "correct",   "labels")
    incorrect_img_dir = os.path.join(FEEDBACK_DIR, "incorrect", "images")
    incorrect_lbl_dir = os.path.join(FEEDBACK_DIR, "incorrect", "labels")
    for d in [correct_img_dir, correct_lbl_dir, incorrect_img_dir, incorrect_lbl_dir]:
        os.makedirs(d, exist_ok=True)

    summary = {
        "total":             0,
        "correct":           0,
        "wrong":             0,
        "no_detection":      0,
        "per_class_correct": {i: 0 for i in range(len(CLASS_NAMES))},
        "per_class_wrong":   {i: 0 for i in range(len(CLASS_NAMES))},
        "wrong_examples":    [],
    }

    for idx, (img_path, lbl_path) in enumerate(pairs):
        if progress_cb:
            progress_cb(idx, len(pairs))

        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w    = img.shape[:2]
        gt_boxes = read_yolo_label(lbl_path, w, h)
        if not gt_boxes:
            continue

        pred_boxes = run_inference(model, img, conf=conf_threshold)
        summary["total"] += 1

        ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        base = f"{ts}_{os.path.basename(img_path)}"
        base_txt = base.rsplit(".", 1)[0] + ".txt"

        correct = is_prediction_correct(pred_boxes, gt_boxes, iou_threshold)

        if correct:
            summary["correct"] += 1
            cv2.imwrite(os.path.join(correct_img_dir, base), img)
            shutil.copy(lbl_path, os.path.join(correct_lbl_dir, base_txt))
            cv2.imwrite(os.path.join(IMG_TRAIN, base), img)
            shutil.copy(lbl_path, os.path.join(LBL_TRAIN, base_txt))
            for g_cls, *_ in gt_boxes:
                if g_cls < len(CLASS_NAMES):
                    summary["per_class_correct"][g_cls] += 1
            session_state.log.append({
                "file": os.path.basename(img_path), "verdict": "correct",
                "ts": datetime.now().isoformat(), "source": "batch", "split": "train",
            })
            session_state.score += 10
        else:
            summary["wrong"] += 1
            if not pred_boxes:
                summary["no_detection"] += 1
            cv2.imwrite(os.path.join(incorrect_img_dir, base), img)
            shutil.copy(lbl_path, os.path.join(incorrect_lbl_dir, base_txt))
            hard_base = f"HARD_{base}"
            cv2.imwrite(os.path.join(IMG_TRAIN, hard_base), img)
            shutil.copy(lbl_path, os.path.join(LBL_TRAIN, f"HARD_{base_txt}"))
            for g_cls, *_ in gt_boxes:
                if g_cls < len(CLASS_NAMES):
                    summary["per_class_wrong"][g_cls] += 1
            if len(summary["wrong_examples"]) < 9:
                summary["wrong_examples"].append((img.copy(), pred_boxes, gt_boxes))
            session_state.log.append({
                "file": os.path.basename(img_path), "verdict": "incorrect",
                "ts": datetime.now().isoformat(), "source": "batch",
                "hard_negative": True, "split": "train",
            })
            session_state.score = max(0, session_state.score - 5)

    return summary
