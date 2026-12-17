"""Excavation safety assessment, clearance/buffer zone calculation, and risk alerting module."""

from __future__ import annotations

from typing import Any


def assess_excavation_safety(
    utilities: list[dict[str, Any]],
    planned_depth_m: float = 1.5,
    buffer_m: float = 0.5,
    excavation_x_range: tuple[float, float] = (0.0, 10.0),
) -> dict[str, Any]:
    """Evaluate utility strike risks against the planned excavation depth and safety buffer."""
    x_min, x_max = excavation_x_range
    evaluations: list[dict[str, Any]] = []
    critical_count = 0
    caution_count = 0
    safe_count = 0

    for utility in utilities:
        x_m = float(utility["x_m"])
        depth_m = float(utility["depth_m"])
        in_x_zone = x_min <= x_m <= x_max
        clearance_m = depth_m - planned_depth_m

        if not in_x_zone:
            risk = "SAFE"
            action = "Outside horizontal excavation boundary; monitor perimeter."
            safe_count += 1
        elif clearance_m <= 0.0:
            risk = "CRITICAL"
            action = "STOP: Utility intersects planned dig depth. Use hydro-vac / hand digging."
            critical_count += 1
        elif clearance_m <= buffer_m:
            risk = "CAUTION"
            action = "Inside safety buffer zone. Expose by hand and reduce mechanical dig depth."
            caution_count += 1
        else:
            risk = "SAFE"
            action = "Adequate vertical clearance below excavation floor."
            safe_count += 1

        evaluations.append(
            {
                "id": utility["id"],
                "label": utility["label"],
                "x_m": round(x_m, 3),
                "depth_m": round(depth_m, 3),
                "clearance_m": round(clearance_m, 3),
                "in_dig_zone": in_x_zone,
                "risk_level": risk,
                "recommendation": action,
            }
        )

    if critical_count > 0:
        overall_risk = "CRITICAL"
        summary_message = (
            f"{critical_count} utility line(s) intersect the planned {planned_depth_m:.2f} m "
            "excavation depth. Mechanical trenching must be halted."
        )
    elif caution_count > 0:
        overall_risk = "CAUTION"
        summary_message = (
            f"{caution_count} utility line(s) fall within the {buffer_m:.2f} m safety buffer. "
            "Proceed with spotter supervision and hand potholing."
        )
    else:
        overall_risk = "SAFE"
        summary_message = "No utilities intersect the planned excavation envelope or safety buffer."

    return {
        "overall_risk": overall_risk,
        "planned_depth_m": round(planned_depth_m, 3),
        "buffer_m": round(buffer_m, 3),
        "excavation_x_range": [round(x_min, 2), round(x_max, 2)],
        "critical_count": critical_count,
        "caution_count": caution_count,
        "safe_count": safe_count,
        "summary_message": summary_message,
        "evaluations": evaluations,
    }
