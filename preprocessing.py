"""GPR B-scan signal preprocessing pipeline (validation, loading, dewow, background removal, gain, CLAHE, and denoising)."""

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MIN_IMAGE_DIMENSION = 64

SAMPLE_PRESETS: list[tuple[str, int, int]] = [
    ("sample_urban_3_utilities.png", 3, 42),
    ("sample_deep_conduit_2_utilities.png", 2, 108),
    ("sample_dense_corridor_4_utilities.png", 4, 256),
]


def _format_file_size(size_bytes: int) -> str:
    """Return a human-readable file size string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _sanitize_filename(filename: str) -> str:
    """Sanitize a filename while preserving its safe base name and extension."""
    path = Path(filename)
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", path.stem).strip("._") or "gpr_scan"
    ext = path.suffix.lower() if path.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS else ".png"
    return f"{stem}{ext}"


def build_image_details(
    image_rgb: np.ndarray,
    filename: str,
    image_format: str,
    color_mode: str,
    size_bytes: int,
    source_type: str,
    saved_path: str | None = None,
) -> dict[str, Any]:
    """Build structured metadata and signal statistics for an uploaded or sample GPR image."""
    height, width = image_rgb.shape[:2]
    channels = image_rgb.shape[2] if image_rgb.ndim == 3 else 1
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return {
        "filename": filename,
        "format": image_format,
        "width": int(width),
        "height": int(height),
        "resolution": f"{width} x {height} px",
        "channels": int(channels),
        "color_mode": color_mode,
        "file_size_bytes": int(size_bytes),
        "file_size_display": _format_file_size(size_bytes),
        "mean_intensity": round(float(np.mean(gray)), 2),
        "std_intensity": round(float(np.std(gray)), 2),
        "source_type": source_type,
        "saved_path": saved_path or "Not saved",
    }


def validate_and_load_gpr_image(
    file_source: Any,
    filename: str | None = None,
    source_type: str = "Uploaded File",
) -> tuple[np.ndarray, dict[str, Any], bytes]:
    """Validate JPG/JPEG/PNG GPR scan bytes, decode safely, and return RGB array, metadata, and raw bytes."""
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists() or not path.is_file():
            raise ValueError(f"Sample image file not found: {path}")
        resolved_name = filename or path.name
        raw_bytes = path.read_bytes()
    else:
        resolved_name = filename or getattr(file_source, "name", "")
        if hasattr(file_source, "getvalue"):
            raw_bytes = file_source.getvalue()
        elif hasattr(file_source, "read"):
            raw_bytes = file_source.read()
        else:
            raise ValueError("Unsupported file input object.")

    ext = Path(resolved_name).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload a JPG, JPEG, or PNG image."
        )

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise ValueError("The selected file is empty (0 bytes).")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File size ({_format_file_size(size_bytes)}) exceeds the 25 MB upload limit."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            image_format = (img.format or ext.lstrip(".")).upper()
            if image_format not in {"JPEG", "JPG", "PNG"}:
                raise ValueError(
                    f"Decoded image format '{image_format}' is not permitted. Use JPG, JPEG, or PNG."
                )
            color_mode = img.mode
            width, height = img.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise ValueError(
                    f"Image dimensions ({width}x{height} px) are too small. "
                    f"Minimum required size is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} px."
                )
            rgb_array = np.array(img.convert("RGB"), dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ValueError("File is not a valid or recognizable image.") from exc
    except OSError as exc:
        raise ValueError(f"Failed to decode image file (file may be corrupted): {exc}") from exc

    details = build_image_details(
        image_rgb=rgb_array,
        filename=resolved_name,
        image_format=image_format,
        color_mode=color_mode,
        size_bytes=size_bytes,
        source_type=source_type,
    )
    return rgb_array, details, raw_bytes


def load_gpr_image(uploaded_file: Any) -> np.ndarray:
    """Validate and load a JPG/JPEG/PNG GPR image into a 3-channel RGB uint8 array."""
    rgb_array, _, _ = validate_and_load_gpr_image(uploaded_file)
    return rgb_array


def save_uploaded_scan(
    raw_bytes: bytes,
    filename: str,
    output_dir: Path | str = "outputs",
) -> str:
    """Persist validated uploaded GPR scan bytes into the outputs folder and return the saved path."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = _sanitize_filename(filename)
    target = out_path / f"scan_{timestamp}_{safe_name}"
    target.write_bytes(raw_bytes)
    return str(target)


def save_array_as_png(
    image_rgb: np.ndarray,
    filename_prefix: str,
    output_dir: Path | str = "outputs",
) -> tuple[str, int]:
    """Encode an RGB uint8 array as PNG and save it into the outputs folder."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_prefix = re.sub(r"[^A-Za-z0-9._-]", "_", filename_prefix).strip("._") or "simulated_scan"
    target = out_path / f"{safe_prefix}_{timestamp}.png"
    buf = io.BytesIO()
    Image.fromarray(image_rgb).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    target.write_bytes(png_bytes)
    return str(target), len(png_bytes)


def generate_synthetic_gpr_bscan(
    width: int = 800,
    height: int = 480,
    num_utilities: int = 3,
    seed: int = 42,
) -> np.ndarray:
    """Generate a realistic simulated GPR B-scan radargram with hyperbolic reflections."""
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width), 128.0, dtype=np.float32)

    # Ground surface direct-wave coupling bands near top of radargram
    y_idx = np.arange(height, dtype=np.float32)[:, None]
    direct_wave = 55.0 * np.exp(-((y_idx - 22.0) ** 2) / 36.0) - 42.0 * np.exp(
        -((y_idx - 35.0) ** 2) / 48.0
    )
    canvas += direct_wave

    # Subtle horizontal soil stratification layers
    for layer_y in (130.0, 245.0, 360.0):
        canvas += 10.0 * np.sin((y_idx - layer_y) / 6.0) * np.exp(
            -((y_idx - layer_y) ** 2) / 140.0
        )

    # Embed hyperbolic signatures for buried utilities
    x_idx = np.arange(width, dtype=np.float32)[None, :]
    preset_targets = [
        (0.22 * width, 0.34 * height, 58.0, 95.0),
        (0.54 * width, 0.56 * height, 72.0, 78.0),
        (0.79 * width, 0.42 * height, 52.0, 88.0),
        (0.38 * width, 0.72 * height, 65.0, 70.0),
    ]
    for x0, y0, spread, amp in preset_targets[: max(1, min(num_utilities, 4))]:
        dx = (x_idx - x0) / spread
        hyperbola_y = y0 + 26.0 * np.sqrt(1.0 + dx * dx) - 26.0
        dist = y_idx - hyperbola_y
        envelope = np.exp(-(dx * dx) / 2.2)
        wavelet = np.exp(-(dist * dist) / 36.0) - 0.65 * np.exp(-((dist - 10.0) ** 2) / 44.0)
        canvas += amp * envelope * wavelet

    # Add realistic clutter / speckle noise
    noise = rng.normal(0.0, 9.5, size=(height, width)).astype(np.float32)
    canvas = np.clip(canvas + noise, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2RGB)


def ensure_sample_images(sample_dir: Path | str = "sample_data") -> list[Path]:
    """Ensure sample_data/ contains simulated GPR PNG images and return all valid sample image paths."""
    sample_path = Path(sample_dir)
    sample_path.mkdir(parents=True, exist_ok=True)

    existing = sorted(
        p
        for p in sample_path.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    )
    if not existing:
        for filename, num_utilities, seed in SAMPLE_PRESETS:
            img = generate_synthetic_gpr_bscan(num_utilities=num_utilities, seed=seed)
            Image.fromarray(img).save(sample_path / filename, format="PNG")
        existing = sorted(
            p
            for p in sample_path.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
        )
    return existing


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB or BGR image array to single-channel uint8 grayscale."""
    if image.ndim == 2:
        return image.astype(np.uint8)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def apply_gaussian_blur(gray: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Apply OpenCV Gaussian smoothing with an enforced odd kernel size >= 3."""
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(gray, (k, k), 0)


def apply_noise_reduction(
    gray: np.ndarray,
    method: str = "Non-Local Means",
    strength: int = 7,
) -> np.ndarray:
    """Reduce radargram speckle noise using the selected OpenCV denoising filter."""
    if method == "None" or strength <= 0:
        return gray
    if method == "Non-Local Means":
        return cv2.fastNlMeansDenoising(
            gray, None, h=float(strength), templateWindowSize=7, searchWindowSize=21
        )
    if method == "Bilateral Filter":
        sigma = float(max(10, strength * 8))
        return cv2.bilateralFilter(gray, d=5, sigmaColor=sigma, sigmaSpace=sigma)
    if method == "Median Filter":
        k = max(3, int(strength) if int(strength) % 2 == 1 else int(strength) + 1)
        k = min(k, 9)
        return cv2.medianBlur(gray, k)
    return gray


def apply_contrast_enhancement(
    gray: np.ndarray,
    method: str = "CLAHE",
    clip_limit: float = 2.5,
    tile_grid: int = 8,
) -> np.ndarray:
    """Enhance hyperbolic reflection visibility using OpenCV contrast methods."""
    if method == "None":
        return gray
    if method == "CLAHE":
        clahe = cv2.createCLAHE(
            clipLimit=max(0.5, float(clip_limit)),
            tileGridSize=(max(2, int(tile_grid)), max(2, int(tile_grid))),
        )
        return clahe.apply(gray)
    if method == "Histogram Equalization":
        return cv2.equalizeHist(gray)
    if method == "Contrast Stretching":
        return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return gray


def resize_gpr_image(
    image: np.ndarray,
    target_width: int,
    target_height: int,
) -> np.ndarray:
    """Resize a GPR image using area interpolation for downscaling and cubic for upscaling."""
    src_h, src_w = image.shape[:2]
    tgt_w = max(64, int(target_width))
    tgt_h = max(64, int(target_height))
    if (src_w, src_h) == (tgt_w, tgt_h):
        return image
    interp = cv2.INTER_AREA if (tgt_w < src_w or tgt_h < src_h) else cv2.INTER_CUBIC
    return cv2.resize(image, (tgt_w, tgt_h), interpolation=interp)


def preprocess_gpr_image(
    image: np.ndarray,
    apply_grayscale: bool = True,
    apply_gaussian: bool = True,
    gaussian_kernel: int = 3,
    noise_method: str = "Non-Local Means",
    noise_strength: int = 7,
    contrast_method: str = "CLAHE",
    clahe_clip_limit: float = 2.5,
    target_size: tuple[int, int] | None = None,
    apply_dewow: bool = True,
    apply_bg_removal: bool = True,
    apply_gain: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run the OpenCV & GPR conditioning pipeline and return an RGB image plus before/after metrics."""
    orig_h, orig_w = image.shape[:2]
    orig_gray = convert_to_grayscale(image)
    applied_steps: list[str] = []

    if apply_grayscale:
        work_gray = orig_gray.copy()
        applied_steps.append("Grayscale Conversion")
        lab_ab = None
    else:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        work_gray, l_a, l_b = cv2.split(lab)
        lab_ab = (l_a, l_b)

    # Optional GPR radargram trace conditioning in float32 before uint8 OpenCV filters
    if apply_dewow or apply_bg_removal or apply_gain:
        work_f = work_gray.astype(np.float32)
        if apply_dewow:
            trace_trend = cv2.GaussianBlur(work_f, (1, 51), 0)
            work_f = work_f - trace_trend + 128.0
            applied_steps.append("Dewow Filter")
        if apply_bg_removal:
            row_mean = np.mean(work_f, axis=1, keepdims=True)
            work_f = work_f - row_mean + 128.0
            applied_steps.append("Background Removal")
        if apply_gain:
            depth_factor = np.linspace(1.0, 2.1, work_f.shape[0], dtype=np.float32)[:, None]
            work_f = (work_f - 128.0) * depth_factor + 128.0
            applied_steps.append("Time-Varying Gain")
        work_gray = np.clip(work_f, 0.0, 255.0).astype(np.uint8)

    if apply_gaussian:
        work_gray = apply_gaussian_blur(work_gray, kernel_size=gaussian_kernel)
        k_used = gaussian_kernel if gaussian_kernel % 2 == 1 else gaussian_kernel + 1
        applied_steps.append(f"Gaussian Blur (k={max(3, k_used)})")

    if noise_method != "None" and noise_strength > 0:
        work_gray = apply_noise_reduction(work_gray, method=noise_method, strength=noise_strength)
        applied_steps.append(f"Noise Reduction ({noise_method})")

    if contrast_method != "None":
        work_gray = apply_contrast_enhancement(
            work_gray, method=contrast_method, clip_limit=clahe_clip_limit
        )
        applied_steps.append(f"Contrast Enhancement ({contrast_method})")

    if lab_ab is None:
        processed_rgb = cv2.cvtColor(work_gray, cv2.COLOR_GRAY2RGB)
    else:
        merged_lab = cv2.merge([work_gray, lab_ab[0], lab_ab[1]])
        processed_rgb = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)

    if target_size is not None:
        tgt_w, tgt_h = target_size
        resized = resize_gpr_image(processed_rgb, target_width=tgt_w, target_height=tgt_h)
        if resized.shape[:2] != processed_rgb.shape[:2]:
            applied_steps.append(f"Image Resize ({tgt_w}x{tgt_h} px)")
        processed_rgb = resized

    proc_h, proc_w = processed_rgb.shape[:2]
    proc_gray = convert_to_grayscale(processed_rgb)
    metrics = {
        "applied_steps": applied_steps,
        "original_resolution": f"{orig_w} x {orig_h} px",
        "processed_resolution": f"{proc_w} x {proc_h} px",
        "original_mean_intensity": round(float(np.mean(orig_gray)), 2),
        "processed_mean_intensity": round(float(np.mean(proc_gray)), 2),
        "original_contrast_std": round(float(np.std(orig_gray)), 2),
        "processed_contrast_std": round(float(np.std(proc_gray)), 2),
    }
    return processed_rgb, metrics
