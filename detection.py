"""AI-based underground utility and hyperbola detection module using Ultralytics YOLO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

UTILITY_CLASSES: tuple[str, ...] = (
    "Water Pipeline",
    "Drainage Pipeline",
    "Electrical Cable",
    "Communication Cable",
)

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "Water Pipeline": (56, 189, 248),
    "Drainage Pipeline": (52, 211, 153),
    "Electrical Cable": (245, 158, 11),
    "Communication Cable": (192, 132, 252),
}

_CLASS_ALIAS_MAP: dict[str, str] = {
    "water": "Water Pipeline",
    "water_pipe": "Water Pipeline",
    "water_pipeline": "Water Pipeline",
    "waterpipe": "Water Pipeline",
    "drainage": "Drainage Pipeline",
    "drainage_pipe": "Drainage Pipeline",
    "drainage_pipeline": "Drainage Pipeline",
    "sewer": "Drainage Pipeline",
    "sewer_pipe": "Drainage Pipeline",
    "electrical": "Electrical Cable",
    "electric": "Electrical Cable",
    "electrical_cable": "Electrical Cable",
    "electric_cable": "Electrical Cable",
    "power_cable": "Electrical Cable",
    "power": "Electrical Cable",
    "communication": "Communication Cable",
    "communication_cable": "Communication Cable",
    "comm_cable": "Communication Cable",
    "telecom": "Communication Cable",
    "fiber": "Communication Cable",
    "fiber_cable": "Communication Cable",
}

_MODEL_CACHE: dict[str, Any] = {}


def list_available_models(models_dir: Path | str = "models") -> list[str]:
    """Return sorted paths of trained YOLO .pt weight files in the models directory."""
    model_path = Path(models_dir)
    if not model_path.exists():
        return []
    return sorted(str(p) for p in model_path.glob("*.pt") if p.is_file())


def normalize_utility_label(raw_label: str) -> str:
    """Map model class labels to the canonical 4 utility categories when recognized."""
    cleaned = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in _CLASS_ALIAS_MAP:
        return _CLASS_ALIAS_MAP[cleaned]
    for alias, canonical in _CLASS_ALIAS_MAP.items():
        if alias in cleaned:
            return canonical
    return raw_label.strip() or "Unknown Utility"


def _load_yolo_model(model_path: str) -> Any:
    """Load and cache an Ultralytics YOLO model from disk."""
    resolved = str(Path(model_path).resolve())
    if resolved not in _MODEL_CACHE:
        from ultralytics import YOLO

        _MODEL_CACHE[resolved] = YOLO(resolved)
    return _MODEL_CACHE[resolved]


def _draw_detections(
    image: np.ndarray,
    detections: list[dict[str, Any]],
    is_simulated: bool,
) -> np.ndarray:
    """Render color-coded bounding boxes, labels, confidence scores, and apex markers."""
    annotated = (
        cv2.cvtColor(image, cv2.COLOR_GRAY2RGB) if image.ndim == 2 else image.copy()
    )
    height, width = annotated.shape[:2]

    if is_simulated:
        banner_h = 30
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (width, banner_h), (120, 53, 15), -1)
        annotated = cv2.addWeighted(overlay, 0.85, annotated, 0.15, 0)
        cv2.putText(
            annotated,
            "SIMULATED DEMONSTRATION OUTPUT - NOT A REAL YOLO PREDICTION",
            (12, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (254, 243, 199),
            1,
            cv2.LINE_AA,
        )

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        ax, ay = det["apex_x"], det["apex_y"]
        color = CLASS_COLORS.get(det["label"], (56, 189, 248))
        sim_tag = " [SIM]" if det.get("is_simulated") else ""
        label_text = f"{det['id']} | {det['label']}{sim_tag} ({det['confidence']:.0%})"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.circle(annotated, (ax, ay), 5, (250, 204, 21), -1)

        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        label_y1 = max(32 if is_simulated else 2, y1 - th - 10)
        label_y2 = label_y1 + th + 8
        cv2.rectangle(
            annotated,
            (x1, label_y1),
            (min(width - 1, x1 + tw + 10), label_y2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label_text,
            (x1 + 5, label_y2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (15, 23, 42),
            1,
            cv2.LINE_AA,
        )

    return annotated


def _run_yolo_inference(
    image: np.ndarray,
    model_path: str,
    conf_threshold: float,
    iou_threshold: float,
) -> list[dict[str, Any]]:
    """Run Ultralytics YOLO inference using trained model weights."""
    path = Path(model_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"YOLO model weights not found: {model_path}")

    model = _load_yolo_model(str(path))
    results = model.predict(
        source=image,
        conf=float(conf_threshold),
        iou=float(iou_threshold),
        verbose=False,
    )

    detections: list[dict[str, Any]] = []
    if not results or results[0].boxes is None:
        return detections

    boxes = results[0].boxes
    names = results[0].names or {}
    parsed: list[tuple[int, int, int, int, str, float]] = []

    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        cls_id = int(box.cls[0].item())
        conf = round(float(box.conf[0].item()), 3)
        raw_name = str(names.get(cls_id, f"Utility-{cls_id}"))
        label = normalize_utility_label(raw_name)
        parsed.append((x1, y1, x2, y2, label, conf))

    # Order left-to-right for stable utility IDs
    parsed.sort(key=lambda item: item[0])
    for idx, (x1, y1, x2, y2, label, conf) in enumerate(parsed, start=1):
        detections.append(
            {
                "id": f"U-{idx:02d}",
                "label": label,
                "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "apex_x": int((x1 + x2) / 2),
                "apex_y": int(y1 + 0.2 * (y2 - y1)),
                "is_simulated": False,
                "prediction_mode": "Trained YOLO Model",
                "source": path.name,
            }
        )
    return detections


def _simulate_demo_detections(
    image: np.ndarray,
    conf_threshold: float,
) -> list[dict[str, Any]]:
    """Generate clearly labelled simulated demonstration detections when no YOLO weights exist."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape

    work = gray.astype(np.float32)
    energy = np.abs(work - np.median(work))
    top_cutoff = int(0.14 * height)
    energy[:top_cutoff, :] = 0.0

    thresh_val = np.percentile(energy, 93)
    binary = (energy >= max(thresh_val, 22.0)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 11))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(350, int(0.002 * width * height))

    candidates: list[tuple[int, int, int, int, float]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h >= min_area and w >= 24 and h >= 14:
            roi = energy[y : y + h, x : x + w]
            peak_score = float(np.max(roi)) / (float(np.max(energy)) + 1e-6)
            sim_conf = round(min(0.95, max(0.45, 0.52 + 0.40 * peak_score)), 3)
            if sim_conf >= conf_threshold:
                candidates.append((x, y, w, h, sim_conf))

    candidates.sort(key=lambda b: b[0])
    detections: list[dict[str, Any]] = []
    for idx, (x, y, w, h, sim_conf) in enumerate(candidates, start=1):
        pad_x = int(0.12 * w)
        pad_y = int(0.15 * h)
        x1 = max(0, x - pad_x)
        y1 = max(top_cutoff, y - pad_y)
        x2 = min(width - 1, x + w + pad_x)
        y2 = min(height - 1, y + h + pad_y)
        rel_depth = (y1 + 0.25 * (y2 - y1)) / max(1, height)

        # Assign simulated utility categories across the 4 target utility types
        if rel_depth > 0.60:
            sim_label = "Drainage Pipeline"
        elif rel_depth < 0.36:
            sim_label = "Communication Cable" if idx % 2 == 0 else "Electrical Cable"
        else:
            sim_label = UTILITY_CLASSES[(idx - 1) % len(UTILITY_CLASSES)]

        detections.append(
            {
                "id": f"U-{idx:02d}",
                "label": sim_label,
                "confidence": sim_conf,
                "bbox": [x1, y1, x2, y2],
                "apex_x": int((x1 + x2) / 2),
                "apex_y": int(y1 + 0.25 * (y2 - y1)),
                "is_simulated": True,
                "prediction_mode": "Simulated Demonstration",
                "source": "Simulated Demo (No .pt weights)",
            }
        )
    return detections


def detect_utilities(
    image: np.ndarray,
    model_path: str | None = None,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.45,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Detect and classify subsurface utilities via trained YOLO weights or simulated demo mode."""
    use_yolo = bool(model_path)
    if use_yolo and model_path is not None:
        detections = _run_yolo_inference(
            image=image,
            model_path=model_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
        )
        is_simulated = False
        mode_label = "Trained Ultralytics YOLO Model"
        model_name = Path(model_path).name
    else:
        detections = _simulate_demo_detections(image=image, conf_threshold=conf_threshold)
        is_simulated = True
        mode_label = "Simulated Demonstration Mode (Not a Real YOLO Prediction)"
        model_name = "None (Simulated Demo)"

    annotated = _draw_detections(image, detections, is_simulated=is_simulated)
    class_counts = {cls_name: 0 for cls_name in UTILITY_CLASSES}
    for det in detections:
        lbl = det["label"]
        class_counts[lbl] = class_counts.get(lbl, 0) + 1

    summary: dict[str, Any] = {
        "is_simulated": is_simulated,
        "mode_label": mode_label,
        "model_name": model_name,
        "total_detections": len(detections),
        "class_counts": class_counts,
    }
    return annotated, detections, summary
