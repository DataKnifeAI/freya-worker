"""Parse A1111 ADetailer keys and geometry for a face second pass."""

from __future__ import annotations

from typing import Any


def _meta_get(meta: dict[str, Any], *keys: str) -> Any:
    lower = {str(k).lower(): v for k, v in meta.items()}
    for key in keys:
        if key.lower() in lower:
            return lower[key.lower()]
    return None


def _as_float(raw: Any, default: float) -> float:
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _as_int(raw: Any, default: int) -> int:
    return int(_as_float(raw, float(default)))


def _as_bool(raw: Any, default: bool = True) -> bool:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def parse_adetailer(meta: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(meta, dict):
        return None
    model = _meta_get(meta, "ADetailer model", "adetailerModel", "adetailer_model")
    name = str(model or "").strip()
    if not name or name.lower() in {"none", "false", "off"}:
        return None
    return {
        "model": name,
        "confidence": _as_float(_meta_get(meta, "ADetailer confidence", "adetailerConfidence"), 0.3),
        "denoising": _as_float(
            _meta_get(meta, "ADetailer denoising strength", "adetailerDenoisingStrength"),
            0.4,
        ),
        "mask_blur": _as_int(_meta_get(meta, "ADetailer mask blur", "adetailerMaskBlur"), 4),
        "dilate": _as_int(_meta_get(meta, "ADetailer dilate erode", "adetailerDilateErode"), 4),
        "padding": _as_int(_meta_get(meta, "ADetailer inpaint padding", "adetailerInpaintPadding"), 32),
        "only_masked": _as_bool(
            _meta_get(meta, "ADetailer inpaint only masked", "adetailerInpaintOnlyMasked"),
            True,
        ),
    }


def expand_box(
    box: tuple[int, int, int, int],
    padding: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(v) for v in box)
    pad = max(0, int(padding))
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(width, x2 + pad)
    y2 = min(height, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return (0, 0, width, height)
    return (x1, y1, x2, y2)


def paste_refined_crop(image, crop, box: tuple[int, int, int, int]):
    """Paste a refined crop onto a copy of image at box (x1,y1,x2,y2)."""
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    out = image.copy()
    fitted = crop.resize((w, h)) if crop.size != (w, h) else crop
    out.paste(fitted, (x1, y1))
    return out


def apply_adetailer(image, params, detect, refine_crop):
    """Run detect → expand → refine → paste. detect/refine_crop are injected."""
    if not params:
        return image, 0
    width, height = image.size
    boxes = detect(image, params) or []
    count = 0
    out = image
    pad = int(params.get("padding") or 0)
    for box in boxes:
        expanded = expand_box(tuple(box), pad, width, height)
        x1, y1, x2, y2 = expanded
        crop = out.crop(expanded) if hasattr(out, "crop") else None
        if crop is None:
            continue
        refined = refine_crop(crop, params)
        out = paste_refined_crop(out, refined, expanded)
        count += 1
    return out, count


def detect_faces(image, params=None):
    """Haar face boxes. Empty if OpenCV is missing or nothing is found."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []
    arr = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        return []
    hits = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)
    boxes = []
    for (x, y, w, h) in hits:
        boxes.append((int(x), int(y), int(x + w), int(y + h)))
    return boxes
