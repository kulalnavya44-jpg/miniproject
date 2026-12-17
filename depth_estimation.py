"""Subsurface depth, wave velocity, and horizontal position estimation from GPR hyperbola signatures."""

from __future__ import annotations

import math
from typing import Any

SPEED_OF_LIGHT_M_NS = 0.299792458

SOIL_DIELECTRIC_PRESETS: dict[str, float] = {
    "Dry Sand": 4.5,
    "Concrete": 6.5,
    "Dry Clay / Loam": 7.5,
    "Moist Soil (Typical)": 9.0,
    "Wet Sand": 16.0,
    "Saturated Clay": 22.0,
}


def compute_wave_velocity(dielectric_constant: float) -> float:
    """Compute electromagnetic wave velocity (m/ns) from relative permittivity."""
    eps = float(dielectric_constant)
    if eps < 1.0:
        raise ValueError("Relative permittivity (dielectric constant) must be >= 1.0.")
    return SPEED_OF_LIGHT_M_NS / math.sqrt(eps)


def resolve_wave_velocity(
    dielectric_constant: float,
    velocity_override_m_ns: float | None = None,
) -> tuple[float, str]:
    """Return wave velocity (m/ns) from direct velocity override or dielectric permittivity."""
    if velocity_override_m_ns is not None and velocity_override_m_ns > 0.0:
        vel = float(velocity_override_m_ns)
        if vel > SPEED_OF_LIGHT_M_NS:
            raise ValueError(
                f"Wave velocity ({vel:.4f} m/ns) cannot exceed the speed of light ({SPEED_OF_LIGHT_M_NS:.4f} m/ns)."
            )
        return vel, "Direct Velocity Calibration"
    return compute_wave_velocity(dielectric_constant), "Dielectric Permittivity Model"


def validate_calibration_params(
    image_shape: tuple[int, ...],
    time_window_ns: float,
    scan_length_m: float,
    dielectric_constant: float,
    surface_offset_px: int,
    velocity_override_m_ns: float | None = None,
) -> None:
    """Validate physical GPR calibration parameters before depth calculation."""
    if len(image_shape) < 2 or image_shape[0] <= 0 or image_shape[1] <= 0:
        raise ValueError("Invalid radargram image shape for depth estimation.")
    if scan_length_m <= 0.0:
        raise ValueError("Horizontal scan length must be greater than 0 metres.")
    if time_window_ns <= 0.0:
        raise ValueError("GPR two-way time window must be greater than 0 ns.")
    if dielectric_constant < 1.0:
        raise ValueError("Relative permittivity (εr) must be at least 1.0.")
    if surface_offset_px < 0 or surface_offset_px >= int(image_shape[0]):
        raise ValueError(
            f"Surface time-zero offset ({surface_offset_px} px) must be between 0 and {int(image_shape[0]) - 1} px."
        )
    if velocity_override_m_ns is not None and velocity_override_m_ns <= 0.0:
        raise ValueError("Direct wave velocity override must be greater than 0 m/ns.")


def estimate_utility_depths(
    detections: list[dict[str, Any]],
    image_shape: tuple[int, ...],
    time_window_ns: float = 30.0,
    scan_length_m: float = 10.0,
    dielectric_constant: float = 9.0,
    surface_offset_px: int = 24,
    horizontal_start_m: float = 0.0,
    velocity_override_m_ns: float | None = None,
    is_calibrated: bool = False,
) -> list[dict[str, Any]]:
    """Estimate depth and horizontal position (metres) from hyperbola pixel coordinates."""
    validate_calibration_params(
        image_shape=image_shape,
        time_window_ns=time_window_ns,
        scan_length_m=scan_length_m,
        dielectric_constant=dielectric_constant,
        surface_offset_px=surface_offset_px,
        velocity_override_m_ns=velocity_override_m_ns,
    )

    height, width = int(image_shape[0]), int(image_shape[1])
    velocity_m_ns, velocity_source = resolve_wave_velocity(
        dielectric_constant=dielectric_constant,
        velocity_override_m_ns=velocity_override_m_ns,
    )
    effective_height = max(1, height - int(surface_offset_px))
    status_label = "Calibrated" if is_calibrated else "Illustrative (Uncalibrated)"

    enriched: list[dict[str, Any]] = []
    for det in detections:
        apex_x = float(det.get("apex_x", 0.0))
        apex_y = float(det.get("apex_y", 0.0))
        x1, y1, x2, y2 = det.get("bbox", [0, 0, 10, 10])

        x_m = float(horizontal_start_m) + (apex_x / max(1, width)) * float(scan_length_m)
        norm_y = max(0.0, apex_y - float(surface_offset_px)) / effective_height
        two_way_time_ns = norm_y * float(time_window_ns)
        depth_m = (velocity_m_ns * two_way_time_ns) / 2.0

        box_width_m = ((x2 - x1) / max(1, width)) * float(scan_length_m)
        est_diameter_m = max(0.05, min(0.60, box_width_m * 0.25))

        depth_str = f"{depth_m:.2f} m" if is_calibrated else f"{depth_m:.2f} m (Illustrative)"
        horiz_str = f"{x_m:.2f} m" if is_calibrated else f"{x_m:.2f} m (Illustrative)"

        enriched.append(
            {
                **det,
                "x_m": round(x_m, 3),
                "depth_m": round(depth_m, 3),
                "depth_display": depth_str,
                "horizontal_display": horiz_str,
                "two_way_time_ns": round(two_way_time_ns, 2),
                "wave_velocity_m_ns": round(velocity_m_ns, 4),
                "velocity_source": velocity_source,
                "estimated_diameter_m": round(est_diameter_m, 3),
                "is_calibrated": bool(is_calibrated),
                "calibration_status": status_label,
            }
        )

    return enriched


def summarize_depth_estimates(
    utilities: list[dict[str, Any]],
    is_calibrated: bool,
    velocity_m_ns: float,
    velocity_source: str,
) -> dict[str, Any]:
    """Build summary metrics for the Depth Estimation dashboard view."""
    depths = [float(u["depth_m"]) for u in utilities] if utilities else []
    return {
        "count": len(utilities),
        "shallowest_m": min(depths) if depths else None,
        "deepest_m": max(depths) if depths else None,
        "mean_depth_m": (sum(depths) / len(depths)) if depths else None,
        "velocity_m_ns": round(float(velocity_m_ns), 4),
        "velocity_source": velocity_source,
        "is_calibrated": bool(is_calibrated),
        "status_label": "Calibrated" if is_calibrated else "Illustrative (Uncalibrated)",
    }
