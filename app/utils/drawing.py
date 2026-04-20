"""
app/utils/drawing.py
PIL/OpenCV drawing helpers for bounding-box visualisation.
"""

import io
import base64

import cv2
import numpy as np
from PIL import Image, ImageDraw

from config.settings import CLASS_NAMES, CLASS_COLORS


def pil_to_b64(pil_img: Image.Image) -> str:
    """Encode a PIL image to a base-64 JPEG string."""
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def draw_boxes_pil(image_bgr, boxes: list) -> Image.Image:
    """
    Draw bounding boxes on a BGR numpy array and return a PIL RGB image.
    boxes items: (cls_id, x1, y1, x2, y2) or (cls_id, x1, y1, x2, y2, conf)
    """
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw    = ImageDraw.Draw(pil_img)

    for box in boxes:
        if len(box) == 6:
            cls_id, x1, y1, x2, y2, conf = box
            label = (
                f"{CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else cls_id}"
                f"  {conf:.0%}"
            )
        else:
            cls_id, x1, y1, x2, y2 = box
            label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)

        hex_c = CLASS_COLORS.get(cls_id, "#ffffff")
        color = (int(hex_c[1:3], 16), int(hex_c[3:5], 16), int(hex_c[5:7], 16))

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        tw = len(label) * 8
        th = 18
        draw.rectangle(
            [x1, max(y1 - th - 4, 0), x1 + tw + 8, max(y1, th + 4)],
            fill=color,
        )
        draw.text((x1 + 4, max(y1 - th - 2, 2)), label, fill=(0, 0, 0))

    return pil_img


def draw_gt_and_pred(image_bgr, pred_boxes: list, gt_boxes: list) -> Image.Image:
    """
    Draw GT boxes (green) and prediction boxes (red) side-by-side overlay.
    Used in the batch report wrong-examples preview.
    """
    img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw    = ImageDraw.Draw(pil_img)

    for g_cls, gx1, gy1, gx2, gy2 in gt_boxes:
        draw.rectangle([gx1, gy1, gx2, gy2], outline=(0, 255, 100), width=3)
        lbl = CLASS_NAMES[g_cls] if g_cls < len(CLASS_NAMES) else str(g_cls)
        draw.rectangle(
            [gx1, max(gy1 - 18, 0), gx1 + len(lbl) * 8 + 8, max(gy1, 18)],
            fill=(0, 255, 100),
        )
        draw.text((gx1 + 4, max(gy1 - 16, 2)), lbl, fill=(0, 0, 0))

    for pb in pred_boxes:
        p_cls, px1, py1, px2, py2 = pb[0], pb[1], pb[2], pb[3], pb[4]
        draw.rectangle([px1, py1, px2, py2], outline=(255, 60, 60), width=2)
        plbl = f"pred:{CLASS_NAMES[p_cls]}" if p_cls < len(CLASS_NAMES) else "pred:?"
        draw.text((px1 + 2, py1 + 2), plbl, fill=(255, 60, 60))

    return pil_img
