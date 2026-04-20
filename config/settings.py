"""
config/settings.py
All user-editable configuration lives here.
"""

import os

# ── Page meta ─────────────────────────────────────────────────
PAGE_TITLE = "Waste YOLO Trainer"
PAGE_ICON  = "🗑️"
LAYOUT     = "wide"

# ── Paths ─────────────────────────────────────────────────────
MODEL_PATH   = r"C:\Users\pc\waste-yolo-project\yolo11n.pt"
FEEDBACK_DIR = r"C:\Users\pc\Downloads\yolo_feedback"

# ── Training defaults ─────────────────────────────────────────
RETRAIN_EPOCHS = 20
CONF_THRESHOLD = 0.5
IMG_SIZE       = 640
VAL_SPLIT      = 0.20

# ── Classes ───────────────────────────────────────────────────
CLASS_NAMES  = ["metal", "paper", "plastic"]
CLASS_COLORS = {0: "#ffcc00", 1: "#64b5f6", 2: "#ff6b6b"}

# ── MLflow ────────────────────────────────────────────────────
# Set to "http://localhost:5000" if you run the server locally.
# Team members point this to the host PC's IP, e.g. "http://192.168.1.5:5000"
MLFLOW_TRACKING_URI = "http://localhost:5000"
MLFLOW_EXPERIMENT   = "Waste-Detection"
MLFLOW_MODEL_NAME   = "WasteDetector"

# Your name — appears in MLflow to identify who trained what.
TRAINER_NAME = "Omar"   # ← each team member sets their own name here

# When True: load the "Production" model from MLflow at startup instead of MODEL_PATH
USE_MLFLOW_PRODUCTION_MODEL = False

# ── Derived paths (do not edit) ───────────────────────────────
IMG_TRAIN = os.path.join(FEEDBACK_DIR, "images", "train")
IMG_VAL   = os.path.join(FEEDBACK_DIR, "images", "val")
LBL_TRAIN = os.path.join(FEEDBACK_DIR, "labels", "train")
LBL_VAL   = os.path.join(FEEDBACK_DIR, "labels", "val")
DATA_YAML  = os.path.join(FEEDBACK_DIR, "data.yaml")
LOG_FILE   = os.path.join(FEEDBACK_DIR, "feedback_log.json")
MAP_FILE   = os.path.join(FEEDBACK_DIR, "map_history.json")
VER_DIR    = os.path.join(FEEDBACK_DIR, "versions")

# Aliases kept for backwards compat
FEEDBACK_IMAGES = IMG_TRAIN
FEEDBACK_LABELS = LBL_TRAIN
