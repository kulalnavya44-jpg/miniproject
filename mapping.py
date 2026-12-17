"""2D/3D subsurface utility mapping and interactive visualization module using Plotly."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import plotly.graph_objects as go

UTILITY_COLORS: dict[str, str] = {
    "Water Pipeline": "#38BDF8",
    "Drainage Pipeline": "#34D399",
    "Electrical Cable": "#F59E0B",
    "Communication Cable": "#C084FC",
}

UTILITY_SYMBOLS: dict[str, str] = {
    "Water Pipeline": "circle",
    "Drainage Pipeline": "square",
    "Electrical Cable": "diamond",
    "Communication Cable": "triangle-up",
}


def get_utility_color(label: str) -> str:
    """Return consistent display color hex for a utility category."""
    return UTILITY_COLORS.get(label, "#94A3B8")


def infer_continuous_routes(
    utilities: list[dict[str, Any]],
    max_depth_delta_m: float = 0.35,
    max_slope: float = 0.15,
    min_horizontal_sep_m: float = 0.25,
    max_horizontal_gap_m: float = 6.0,
) -> list[dict[str, Any]]:
    """Connect same-class detections into possible continuous routes only when depth and spacing support continuity."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for utility in utilities:
        grouped[str(utility.get("label", "Unknown"))].append(utility)

    routes: list[dict[str, Any]] = []
    for label, items in grouped.items():
        if len(items) < 2:
            continue

        ordered = sorted(items, key=lambda u: float(u["x_m"]))
        current_chain: list[dict[str, Any]] = [ordered[0]]

        for nxt in ordered[1:]:
            prev = current_chain[-1]
            dx = float(nxt["x_m"]) - float(prev["x_m"])
            dz = abs(float(nxt["depth_m"]) - float(prev["depth_m"]))
            slope = (dz / dx) if dx > 0 else float("inf")

            if (
                min_horizontal_sep_m <= dx <= max_horizontal_gap_m
                and dz <= max_depth_delta_m
                and slope <= max_slope
            ):
                current_chain.append(nxt)
            else:
                if len(current_chain) >= 2:
                    routes.append(_build_route_record(label, current_chain))
                current_chain = [nxt]

        if len(current_chain) >= 2:
            routes.append(_build_route_record(label, current_chain))

    return routes


def _build_route_record(label: str, chain: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize a validated continuous route segment."""
    xs = [float(u["x_m"]) for u in chain]
    zs = [float(u["depth_m"]) for u in chain]
    return {
        "label": label,
        "utility_ids": [str(u["id"]) for u in chain],
        "x_coords": xs,
        "depth_coords": zs,
        "span_m": round(xs[-1] - xs[0], 3),
        "max_depth_variation_m": round(max(zs) - min(zs), 3),
        "color": get_utility_color(label),
    }


def create_2d_cross_section(
    utilities: list[dict[str, Any]],
    scan_length_m: float = 10.0,
    horizontal_start_m: float = 0.0,
    max_depth_m: float = 3.0,
    planned_excavation_m: float | None = 1.5,
    buffer_m: float = 0.5,
    connect_supported_routes: bool = True,
    max_depth_delta_m: float = 0.35,
    max_route_gap_m: float = 6.0,
) -> tuple[go.Figure, list[dict[str, Any]]]:
    """Build an interactive 2D subsurface cross-sectional utility map using Plotly."""
    fig = go.Figure()
    x_min = float(horizontal_start_m)
    x_max = x_min + float(scan_length_m)

    # Ground surface horizon
    fig.add_hline(
        y=0.0,
        line_color="#94A3B8",
        line_width=2,
        annotation_text="Ground Surface (0.0 m)",
        annotation_position="top left",
    )

    # Optional excavation plane & safety buffer envelope
    if planned_excavation_m is not None:
        fig.add_hrect(
            y0=planned_excavation_m,
            y1=planned_excavation_m + buffer_m,
            fillcolor="rgba(245, 158, 11, 0.12)",
            line_width=0,
            annotation_text=f"Safety Buffer (+{buffer_m:.2f} m)",
            annotation_position="bottom right",
        )
        fig.add_hline(
            y=planned_excavation_m,
            line_dash="dash",
            line_color="#EF4444",
            line_width=2,
            annotation_text=f"Planned Excavation ({planned_excavation_m:.2f} m)",
            annotation_position="top right",
        )

    inferred_routes: list[dict[str, Any]] = []
    if connect_supported_routes and utilities:
        inferred_routes = infer_continuous_routes(
            utilities,
            max_depth_delta_m=max_depth_delta_m,
            max_horizontal_gap_m=max_route_gap_m,
        )
        for route in inferred_routes:
            fig.add_trace(
                go.Scatter(
                    x=route["x_coords"],
                    y=route["depth_coords"],
                    mode="lines",
                    line={"color": route["color"], "width": 3, "dash": "dot"},
                    name=f"{route['label']} (Possible Route: {' → '.join(route['utility_ids'])})",
                    hovertemplate=(
                        f"<b>Possible Continuous Route ({route['label']})</b><br>"
                        f"Linked Points: {' → '.join(route['utility_ids'])}<br>"
                        f"Span: {route['span_m']:.2f} m | ΔDepth: {route['max_depth_variation_m']:.2f} m"
                        "<extra></extra>"
                    ),
                )
            )

    # Group detected points by utility class for distinct colors & clean legend entries
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for utility in utilities:
        grouped[str(utility.get("label", "Unknown Utility"))].append(utility)

    for label, items in grouped.items():
        color = get_utility_color(label)
        symbol = UTILITY_SYMBOLS.get(label, "circle")
        xs = [float(u["x_m"]) for u in items]
        ys = [float(u["depth_m"]) for u in items]
        sizes = [max(16, float(u.get("estimated_diameter_m", 0.15)) * 90) for u in items]
        point_labels = [
            f"{u['id']}<br>X:{float(u['x_m']):.2f}m | D:{float(u['depth_m']):.2f}m"
            for u in items
        ]
        hover_texts = []
        for u in items:
            horiz_txt = u.get("horizontal_display") or f"{float(u['x_m']):.2f} m"
            depth_txt = u.get("depth_display") or f"{float(u['depth_m']):.2f} m"
            hover_texts.append(
                f"<b>{u['id']} · {label}</b><br>"
                f"Horizontal Position: {horiz_txt}<br>"
                f"Estimated Depth: {depth_txt}<br>"
                f"Confidence: {float(u.get('confidence', 0.0)):.0%}<br>"
                f"Calibration: {u.get('calibration_status', 'Unknown')}"
            )

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                text=point_labels,
                textposition="top center",
                textfont={"color": "#F8FAFC", "size": 11},
                hovertext=hover_texts,
                hoverinfo="text",
                marker={
                    "size": sizes,
                    "color": color,
                    "symbol": symbol,
                    "line": {"color": "#0F172A", "width": 1.8},
                    "opacity": 0.95,
                },
                name=label,
            )
        )

    fig.update_layout(
        title="2D Underground Cross-Sectional Utility Map",
        xaxis_title="Horizontal Position Along Scan (m)",
        yaxis_title="Estimated Depth Below Surface (m)",
        xaxis={
            "range": [x_min, x_max],
            "gridcolor": "rgba(148, 163, 184, 0.15)",
            "zeroline": False,
        },
        yaxis={
            "range": [max_depth_m, -0.35],
            "gridcolor": "rgba(148, 163, 184, 0.15)",
            "zeroline": False,
        },
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": "rgba(10, 22, 40, 0.7)",
        },
        paper_bgcolor="#0A1628",
        plot_bgcolor="#071120",
        font={"color": "#E2E8F0"},
        height=500,
        margin={"l": 55, "r": 30, "t": 85, "b": 50},
    )
    return fig, inferred_routes


def create_3d_utility_map(
    utilities: list[dict[str, Any]],
    scan_length_m: float = 10.0,
    horizontal_start_m: float = 0.0,
    corridor_width_m: float = 4.0,
    max_depth_m: float = 3.0,
    planned_excavation_m: float | None = 1.5,
) -> go.Figure:
    """Build an interactive 3D underground utility corridor model using Plotly."""
    fig = go.Figure()
    x_min = float(horizontal_start_m)
    x_max = x_min + float(scan_length_m)

    for utility in utilities:
        x_val = float(utility["x_m"])
        depth_val = float(utility["depth_m"])
        label = str(utility.get("label", "Unknown Utility"))
        color = get_utility_color(label)
        fig.add_trace(
            go.Scatter3d(
                x=[x_val, x_val],
                y=[0.0, corridor_width_m],
                z=[depth_val, depth_val],
                mode="lines+markers",
                line={"color": color, "width": 8},
                marker={"size": 4, "color": color},
                name=f"{utility['id']} · {label} ({depth_val:.2f} m)",
                hovertemplate=(
                    f"<b>{utility['id']} ({label})</b><br>"
                    f"Horizontal Position: {x_val:.2f} m<br>"
                    f"Estimated Depth: {depth_val:.2f} m<extra></extra>"
                ),
            )
        )

    if planned_excavation_m is not None:
        fig.add_trace(
            go.Surface(
                x=[[x_min, x_max], [x_min, x_max]],
                y=[[0, 0], [corridor_width_m, corridor_width_m]],
                z=[
                    [planned_excavation_m, planned_excavation_m],
                    [planned_excavation_m, planned_excavation_m],
                ],
                colorscale=[[0, "#EF4444"], [1, "#EF4444"]],
                opacity=0.22,
                showscale=False,
                name="Planned Excavation Plane",
            )
        )

    fig.update_layout(
        title="3D Underground Utility Corridor Model",
        scene={
            "xaxis": {"title": "Horizontal X (m)", "range": [x_min, x_max], "backgroundcolor": "#071120"},
            "yaxis": {"title": "Corridor Y (m)", "range": [0, corridor_width_m], "backgroundcolor": "#071120"},
            "zaxis": {"title": "Depth (m)", "range": [max_depth_m, 0], "backgroundcolor": "#071120"},
        },
        paper_bgcolor="#0A1628",
        font={"color": "#E2E8F0"},
        height=520,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
    )
    return fig
