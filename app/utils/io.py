"""
app/utils/io.py
File I/O helpers: labels, feedback log, mAP history, versioning.
"""

import os
import json
import shutil
import random
from datetime import datetime

import cv2

from config.settings import (
    CLASS_NAMES, VAL_SPLIT,
    IMG_TRAIN, IMG_VAL, LBL_TRAIN, LBL_VAL,
    LOG_FILE, MAP_FILE, VER_DIR,
)


# ── Label helpers ─────────────────────────────────────────────

def write_label(label_path: str, boxes: list, img_w: int, img_h: int) -> None:
    """Write YOLO-format label file from pixel-coordinate boxes."""
    with open(label_path, "w") as f:
        for box in boxes:
            cls_id, x1, y1, x2, y2 = box
            cx = ((x1 + x2) / 2) / img_w
            cy = ((y1 + y2) / 2) / img_h
            bw = (x2 - x1) / img_w
            bh = (y2 - y1) / img_h
            f.write(f"{int(cls_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")


def read_yolo_label(label_path: str, img_w: int, img_h: int) -> list:
    """Read a YOLO .txt label file → list of (cls, x1, y1, x2, y2)."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = int((cx - bw / 2) * img_w)
            y1 = int((cy - bh / 2) * img_h)
            x2 = int((cx + bw / 2) * img_w)
            y2 = int((cy + bh / 2) * img_h)
            boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def sanitize_labels(label_dir: str, img_dir: str) -> tuple[int, int]:
    """Clamp out-of-range coords and drop degenerate boxes. Returns (fixed, removed)."""
    fixed = removed = 0
    for fn in os.listdir(label_dir):
        if not fn.endswith(".txt"):
            continue
        lpath = os.path.join(label_dir, fn)
        img_w = img_h = None
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            ipath = os.path.join(img_dir, fn.replace(".txt", ext))
            if os.path.exists(ipath):
                im = cv2.imread(ipath)
                if im is not None:
                    img_h, img_w = im.shape[:2]
                break
        good_lines = []
        with open(lpath) as f:
            lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                removed += 1
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            orig = (cx, cy, bw, bh)
            cx = max(0.0, min(1.0, cx))
            cy = max(0.0, min(1.0, cy))
            bw = max(0.0, min(1.0, bw))
            bh = max(0.0, min(1.0, bh))
            if (cx, cy, bw, bh) != orig:
                fixed += 1
            if img_w and img_h and (bw * img_w < 2 or bh * img_h < 2):
                removed += 1
                continue
            if bw <= 0 or bh <= 0:
                removed += 1
                continue
            good_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        with open(lpath, "w") as f:
            f.writelines(good_lines)
    return fixed, removed


# ── Feedback log ──────────────────────────────────────────────

def load_log() -> list:
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE) as f:
            return json.load(f)
    return []


def save_log(log: list) -> None:
    with open(LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)


# ── mAP history ───────────────────────────────────────────────

def load_map_history() -> list:
    if os.path.exists(MAP_FILE):
        with open(MAP_FILE) as f:
            return json.load(f)
    return []


def save_map_history(history: list) -> None:
    with open(MAP_FILE, "w") as f:
        json.dump(history, f, indent=2)


# ── Feedback sample persistence ───────────────────────────────

def save_feedback_sample(
    image_bgr,
    boxes: list,
    img_name: str,
    hard_negative: bool = False,
) -> str:
    """
    Persist an image + its corrected boxes to the feedback dataset.
    Randomly routes to train/val according to VAL_SPLIT.
    Returns the split name ("train" or "val").
    """
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = f"{ts}_{os.path.basename(img_name)}"
    split = "val" if random.random() < VAL_SPLIT else "train"
    idir = IMG_VAL if split == "val" else IMG_TRAIN
    ldir = LBL_VAL if split == "val" else LBL_TRAIN

    cv2.imwrite(os.path.join(idir, base), image_bgr)
    write_label(
        os.path.join(ldir, base.rsplit(".", 1)[0] + ".txt"),
        boxes, image_bgr.shape[1], image_bgr.shape[0],
    )
    if hard_negative:
        hbase = f"HARD_{base}"
        cv2.imwrite(os.path.join(IMG_TRAIN, hbase), image_bgr)
        write_label(
            os.path.join(LBL_TRAIN, hbase.rsplit(".", 1)[0] + ".txt"),
            boxes, image_bgr.shape[1], image_bgr.shape[0],
        )
    return split


# ── Model versioning ──────────────────────────────────────────

def version_model(src_path: str) -> str:
    """Copy current model to VER_DIR with a timestamp filename."""
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = os.path.join(VER_DIR, f"model_v{ts}.pt")
    try:
        shutil.copy2(src_path, dst)
    except Exception:
        pass
    return dst


def list_versions() -> list[str]:
    """Return all versioned .pt paths, newest first."""
    files = sorted(
        [f for f in os.listdir(VER_DIR) if f.endswith(".pt")],
        reverse=True,
    )
    return [os.path.join(VER_DIR, f) for f in files]


# ── Dataset stats ─────────────────────────────────────────────

def count_classes_in_labels(label_dir: str) -> dict:
    counts = {i: 0 for i in range(len(CLASS_NAMES))}
    for fn in os.listdir(label_dir):
        if not fn.endswith(".txt"):
            continue
        for line in open(os.path.join(label_dir, fn)):
            parts = line.strip().split()
            if parts:
                idx = int(parts[0])
                counts[idx] = counts.get(idx, 0) + 1
    return counts


def check_class_imbalance(counts: dict) -> str | None:
    total = sum(counts.values())
    if total == 0:
        return None
    for i, cnt in counts.items():
        if cnt / total > 0.70:
            return (
                f"⚠️ {CLASS_NAMES[i]} = {cnt}/{total} "
                f"({cnt / total:.0%}). Add more variety!"
            )
    return None


def compute_class_weights(label_dir: str) -> list[float]:
    counts  = count_classes_in_labels(label_dir)
    total   = sum(counts.values())
    if total == 0:
        return [1.0] * len(CLASS_NAMES)
    freqs   = [counts[i] / total for i in range(len(CLASS_NAMES))]
    weights = [1.0 / (f + 1e-6) for f in freqs]
    median  = sorted(weights)[len(weights) // 2]
    return [round(w / median, 3) for w in weights]


# ── Duplicate detection ───────────────────────────────────────

def find_duplicate_images(folder: str) -> tuple[list, int]:
    def avg_hash(path, size=8):
        try:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None
            img = cv2.resize(img, (size, size))
            return (img > img.mean()).flatten().tobytes()
        except Exception:
            return None

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    ]
    hmap: dict[bytes, list] = {}
    for fn in files:
        p = os.path.join(folder, fn)
        h = avg_hash(p)
        if h:
            hmap.setdefault(h, []).append(p)

    groups = [p for p in hmap.values() if len(p) > 1]
    return groups, sum(len(g) - 1 for g in groups)


def remove_duplicates(groups: list) -> int:
    removed = 0
    for group in groups:
        for path in group[1:]:
            try:
                os.remove(path)
                lbl = path.rsplit(".", 1)[0] + ".txt"
                if os.path.exists(lbl):
                    os.remove(lbl)
                removed += 1
            except Exception:
                pass
    return removed
