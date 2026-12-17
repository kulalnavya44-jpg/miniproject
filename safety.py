"""Excavation safety assessment, clearance/buffer calculation, and conflict map highlighting."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

import mapping

RISK_HIGH = "HIGH RISK"
RISK_CAUTION = "CAUTION"
RISK_NONE = "NO DETECTED CONFLICT"

ON_SITE_VERIFICATION_WARNING = (
    "MANDATORY ON-SITE VERIFICATION WARNING: GPR and AI-assisted utility detections are "
    "decision-support estimates subject to soil attenuation, resolution limits, and unmapped "
    "non-metallic assets. Professional on-site utility locating, official utility record "
    "clearance, and physical hand-potholing verification are strictly necessary before any excavation."
)


def _horizontal_distance_to_zone(x_m: float, x_min: float, x_max: float) -> float:
    """Return lateral distance in metres from x_m to the [x_min, x_max] excavation span."""
    if x_m < x_min:
        return x_min - x_m
    if x_m > x_max:
        return x_m - x_max
    return 0.0


def assess_excavation_safety(
    utilities: list[dict[str, Any]],
    planned_depth_m: float = 1.5,
    buffer_m: float = 0.5,
    horizontal_buffer_m: float = 0.5,
    excavation_x_range: tuple[float, float] = (0.0, 10.0),
) -> dict[str, Any]:
    """Compare detected utility coordinates against the proposed excavation area and safety buffers."""
    x_min, x_max = float(excavation_x_range[0]), float(excavation_x_range[1])
    if x_min >= x_max:
        raise ValueError("Excavation start position must be less than excavation end position.")
    if planned_depth_m <= 0.0:
        raise ValueError("Planned excavation depth must be greater than 0 metres.")
    if buffer_m < 0.0 or horizontal_buffer_m < 0.0:
        raise ValueError("Safety buffer margins cannot be negative.")

    evaluations: list[dict[str, Any]] = []
    high_risk_count = 0
    caution_count = 0
    clear_count = 0

    for utility in utilities:
        x_m = float(utility["x_m"])
        depth_m = float(utility["depth_m"])
        in_x_zone = x_min <= x_m <= x_max
        lat_dist_m = _horizontal_distance_to_zone(x_m, x_min, x_max)
        vert_clearance_m = depth_m - float(planned_depth_m)

        if in_x_zone and vert_clearance_m <= 0.0:
            risk = RISK_HIGH
            action = (
                "STOP: Utility intersects proposed excavation zone. Relocate trench or "
                "expose via hydro-vac / hand digging."
            )
            high_risk_count += 1
        elif in_x_zone and vert_clearance_m <= float(buffer_m):
            risk = RISK_CAUTION
            action = (
                "Inside vertical safety buffer below excavation floor. Hand-pothole to "
                "confirm exact depth and enforce spotter control."
            )
            caution_count += 1
        elif (
            not in_x_zone
            and lat_dist_m <= float(horizontal_buffer_m)
            and depth_m <= float(planned_depth_m) + float(buffer_m)
        ):
            risk = RISK_CAUTION
            action = (
                "Within lateral safety buffer of excavation wall. Verify utility alignment "
                "on-site before mechanical digging."
            )
            caution_count += 1
        else:
            risk = RISK_NONE
            action = "Outside proposed excavation envelope and safety buffer."
            clear_count += 1

        evaluations.append(
            {
                "id": utility["id"],
                "label": utility["label"],
                "x_m": round(x_m, 3),
                "depth_m": round(depth_m, 3),
                "vertical_clearance_m": round(vert_clearance_m, 3),
                "lateral_offset_m": round(lat_dist_m, 3),
                "in_excavation_span": in_x_zone,
                "risk_level": risk,
                "recommendation": action,
            }
        )

    if high_risk_count > 0:
        overall_risk = RISK_HIGH
        summary_message = (
            f"{high_risk_count} utility target(s) intersect the proposed {planned_depth_m:.2f} m "
            f"excavation area ({x_min:.2f}–{x_max:.2f} m). Mechanical excavation must not proceed."
        )
    elif caution_count > 0:
        overall_risk = RISK_CAUTION
        summary_message = (
            f"{caution_count} utility target(s) fall within the vertical ({buffer_m:.2f} m) or "
            f"lateral ({horizontal_buffer_m:.2f} m) safety buffer. Hand-dig verification required."
        )
    else:
        overall_risk = RISK_NONE
        summary_message = (
            "No detected utilities intersect the proposed excavation area or configured safety buffers."
        )

    return {
        "overall_risk": overall_risk,
        "planned_depth_m": round(float(planned_depth_m), 3),
        "buffer_m": round(float(buffer_m), 3),
        "horizontal_buffer_m": round(float(horizontal_buffer_m), 3),
        "excavation_x_range": [round(x_min, 2), round(x_max, 2)],
        "high_risk_count": high_risk_count,
        "caution_count": caution_count,
        "clear_count": clear_count,
        "summary_message": summary_message,
        "verification_warning": ON_SITE_VERIFICATION_WARNING,
        "evaluations": evaluations,
    }


def create_conflict_highlight_map(
    utilities: list[dict[str, Any]],
    assessment: dict[str, Any],
    scan_length_m: float = 10.0,
    horizontal_start_m: float = 0.0,
    max_depth_m: float = 3.0,
) -> go.Figure:
    """Plot the proposed excavation area, safety buffers, and highlighted utility conflicts."""
    fig = go.Figure()
    x_axis_min = float(horizontal_start_m)
    x_axis_max = x_axis_min + float(scan_length_m)

    exc_x0, exc_x1 = assessment["excavation_x_range"]
    exc_depth = float(assessment["planned_depth_m"])
    v_buf = float(assessment["buffer_m"])
    h_buf = float(assessment["horizontal_buffer_m"])

    # Ground surface line
    fig.add_hline(
        y=0.0,
        line_color="#94A3B8",
        line_width=2,
        annotation_text="Ground Surface (0.0 m)",
        annotation_position="top left",
    )

    # Outer safety buffer zone
    buf_x0 = max(x_axis_min, exc_x0 - h_buf)
    buf_x1 = min(x_axis_max, exc_x1 + h_buf)
    fig.add_shape(
        type="rect",
        x0=buf_x0,
        x1=buf_x1,
        y0=0.0,
        y1=exc_depth + v_buf,
        fillcolor="rgba(245, 158, 11, 0.12)",
        line={"color": "#F59E0B", "width": 1.5, "dash": "dot"},
        layer="below",
    )

    # Proposed excavation area
    fig.add_shape(
        type="rect",
        x0=exc_x0,
        x1=exc_x1,
        y0=0.0,
        y1=exc_depth,
        fillcolor="rgba(239, 68, 68, 0.22)",
        line={"color": "#EF4444", "width": 2.5, "dash": "dash"},
        layer="below",
    )
    fig.add_annotation(
        x=(exc_x0 + exc_x1) / 2.0,
        y=min(exc_depth * 0.45, max_depth_m * 0.8),
        text=f"<b>Proposed Excavation Area</b><br>{exc_x0:.1f}–{exc_x1:.1f} m · Depth {exc_depth:.2f} m",
        showarrow=False,
        font={"color": "#FCA5A5", "size": 11},
        bgcolor="rgba(69, 10, 10, 0.72)",
        bordercolor="rgba(239, 68, 68, 0.5)",
        borderpad=4,
    )

    eval_by_id = {e["id"]: e for e in assessment.get("evaluations", [])}

    # Plot base utilities colored by type
    for utility in utilities:
        uid = str(utility["id"])
        label = str(utility.get("label", "Unknown"))
        x_val = float(utility["x_m"])
        depth_val = float(utility["depth_m"])
        ev = eval_by_id.get(uid, {})
        risk = ev.get("risk_level", RISK_NONE)
        util_color = mapping.get_utility_color(label)

        fig.add_trace(
            go.Scatter(
                x=[x_val],
                y=[depth_val],
                mode="markers+text",
                text=[f"{uid} ({risk})"],
                textposition="bottom center",
                textfont={"color": "#F8FAFC", "size": 11},
                marker={
                    "size": 16,
                    "color": util_color,
                    "line": {"color": "#0F172A", "width": 1.5},
                },
                name=f"{uid} · {label}",
                hovertemplate=(
                    f"<b>{uid} · {label}</b><br>"
                    f"Position X: {x_val:.2f} m<br>"
                    f"Depth: {depth_val:.2f} m<br>"
                    f"Status: <b>{risk}</b><br>"
                    f"{ev.get('recommendation', '')}<extra></extra>"
                ),
            )
        )

    # Highlight conflict rings for HIGH RISK and CAUTION targets
    conflict_styles = {
        RISK_HIGH: ("#EF4444", "HIGH RISK Highlight"),
        RISK_CAUTION: ("#F59E0B", "CAUTION Buffer Highlight"),
    }
    for risk_level, (ring_color, trace_name) in conflict_styles.items():
        flagged = [
            u for u in utilities if eval_by_id.get(u["id"], {}).get("risk_level") == risk_level
        ]
        if flagged:
            fig.add_trace(
                go.Scatter(
                    x=[float(u["x_m"]) for u in flagged],
                    y=[float(u["depth_m"]) for u in flagged],
                    mode="markers",
                    marker={
                        "size": 30,
                        "color": "rgba(0,0,0,0)",
                        "symbol": "circle-open",
                        "line": {"color": ring_color, "width": 3.5},
                    },
                    name=trace_name,
                    hoverinfo="skip",
                )
            )

    fig.update_layout(
        title="Excavation Conflict & Safety Buffer Map",
        xaxis_title="Horizontal Position Along Scan (m)",
        yaxis_title="Depth Below Ground Surface (m)",
        xaxis={"range": [x_axis_min, x_axis_max], "gridcolor": "rgba(148, 163, 184, 0.15)"},
        yaxis={"range": [max_depth_m, -0.35], "gridcolor": "rgba(148, 163, 184, 0.15)"},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0.0},
        paper_bgcolor="#0A1628",
        plot_bgcolor="#071120",
        font={"color": "#E2E8F0"},
        height=470,
        margin={"l": 55, "r": 30, "t": 85, "b": 50},
    )
    return fig
