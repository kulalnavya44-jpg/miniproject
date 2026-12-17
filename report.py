"""Automated PDF and CSV report generation module using ReportLab and Pandas."""

from __future__ import annotations

import io
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DEFAULT_PROJECT_TITLE = (
    "AI-Based Underground Utility Detection, Mapping and Excavation Safety "
    "Using Simulated GPR Data"
)


def generate_csv_report(utilities: list[dict[str, Any]]) -> bytes:
    """Export detected utility coordinates, depths, and risk data as UTF-8 CSV bytes."""
    df = pd.DataFrame(utilities)
    return df.to_csv(index=False).encode("utf-8")


def _array_to_rl_image(
    image_array: np.ndarray,
    max_width: float = 3.2 * inch,
    max_height: float = 2.1 * inch,
) -> RLImage:
    """Convert an RGB NumPy array into a proportionally scaled ReportLab Image flowable."""
    pil_img = PILImage.fromarray(image_array.astype(np.uint8)).convert("RGB")
    src_w, src_h = pil_img.size
    scale = min(max_width / max(1, src_w), max_height / max(1, src_h))
    disp_w = src_w * scale
    disp_h = src_h * scale

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return RLImage(buf, width=disp_w, height=disp_h)


def _status_color(status: str) -> colors.Color:
    """Return ReportLab color corresponding to excavation risk status."""
    upper = status.upper()
    if upper in {"HIGH RISK", "CRITICAL"}:
        return colors.HexColor("#B91C1C")
    if upper == "CAUTION":
        return colors.HexColor("#B45309")
    return colors.HexColor("#047857")


def generate_pdf_report(
    scan_info: dict[str, Any],
    utilities: list[dict[str, Any]],
    safety_assessment: dict[str, Any],
    raw_image: np.ndarray | None = None,
    processed_image: np.ndarray | None = None,
    annotated_image: np.ndarray | None = None,
    output_dir: Path | str = "outputs",
) -> tuple[bytes, str]:
    """Build a structured ReportLab PDF report with GPR images, utility results, and safety status."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = out_path / f"gpr_safety_report_{timestamp}.pdf"

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
        title="GPR Underground Utility Inspection & Excavation Safety Report",
    )

    styles = getSampleStyleSheet()
    header_title_style = ParagraphStyle(
        "ReportHeaderTitle",
        parent=styles["Title"],
        fontSize=15,
        leading=19,
        textColor=colors.white,
        alignment=0,
    )
    header_sub_style = ParagraphStyle(
        "ReportHeaderSub",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#BAE6FD"),
    )
    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor("#0F2744"),
        spaceBefore=6,
        spaceAfter=4,
    )
    small_note_style = ParagraphStyle(
        "SmallNote",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#334155"),
    )
    warning_style = ParagraphStyle(
        "WarningText",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#78350F"),
    )

    elements: list[Any] = []
    project_title = xml_escape(str(scan_info.get("project_title") or DEFAULT_PROJECT_TITLE))
    site_name_esc = xml_escape(str(scan_info.get("site_name", "Simulated GPR Site")))

    # Dark navy title banner
    banner_table = Table(
        [
            [Paragraph(project_title, header_title_style)],
            [
                Paragraph(
                    f"Inspection Report · Site: {site_name_esc} "
                    f"· Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                    header_sub_style,
                )
            ],
        ],
        colWidths=[7.25 * inch],
    )
    banner_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0B1F3A")),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, 1), (0, 1), 10),
            ]
        )
    )
    elements.append(banner_table)
    elements.append(Spacer(1, 12))

    # Metadata & Excavation Safety Summary
    overall_risk = str(safety_assessment.get("overall_risk", "NO DETECTED CONFLICT"))
    exc_range = safety_assessment.get("excavation_x_range", [0.0, 10.0])
    cat_counts = Counter(str(u.get("label", "Unknown")) for u in utilities)
    cat_summary = ", ".join(f"{k}: {v}" for k, v in cat_counts.items()) if cat_counts else "None"

    is_simulated = any(bool(u.get("is_simulated", False)) for u in utilities)
    is_calibrated = any(bool(u.get("is_calibrated", False)) for u in utilities)
    det_mode = (
        "Simulated Demonstration (Not a real YOLO prediction)"
        if is_simulated
        else str(scan_info.get("detector_backend", "Trained YOLO Model"))
    )
    cal_mode = "Calibrated Survey" if is_calibrated else "Illustrative (Uncalibrated)"

    meta_rows = [
        ["Scan File", str(scan_info.get("scan_name", "Simulated B-Scan"))],
        [
            "Soil & Permittivity",
            f"{scan_info.get('soil_type', 'Moist Soil')} (εr = {scan_info.get('dielectric_constant', 9.0)})",
        ],
        ["Detection Mode", det_mode],
        ["Depth Calibration", cal_mode],
        ["Utility Categories", cat_summary],
        [
            "Proposed Excavation Area",
            f"X: {exc_range[0]:.2f}–{exc_range[1]:.2f} m · Depth: {float(safety_assessment.get('planned_depth_m', 0.0)):.2f} m "
            f"(V-Buffer: {float(safety_assessment.get('buffer_m', 0.0)):.2f} m, H-Buffer: {float(safety_assessment.get('horizontal_buffer_m', 0.0)):.2f} m)",
        ],
        ["Overall Safety Status", overall_risk],
        ["Safety Summary", str(safety_assessment.get("summary_message", ""))],
    ]
    meta_table = Table(meta_rows, colWidths=[1.85 * inch, 5.4 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#0F2744")),
                ("TEXTCOLOR", (1, 6), (1, 6), _status_color(overall_risk)),
                ("FONTNAME", (1, 6), (1, 6), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 10))

    # Mandatory On-Site Verification Notice
    verif_text = xml_escape(
        str(
            safety_assessment.get(
                "verification_warning",
                "MANDATORY ON-SITE VERIFICATION: Professional utility locating and physical "
                "hand-potholing verification are required before any mechanical excavation.",
            )
        )
    )
    warn_box = Table([[Paragraph(f"<b>SAFETY NOTICE:</b> {verif_text}", warning_style)]], colWidths=[7.25 * inch])
    warn_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF3C7")),
                ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#D97706")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(warn_box)
    elements.append(Spacer(1, 10))

    # Embedded GPR Scan & Processed Images
    if raw_image is not None or processed_image is not None:
        elements.append(Paragraph("GPR Scan & Processed Radargram Images", section_style))
        left_cell: Any = (
            _array_to_rl_image(raw_image)
            if raw_image is not None
            else Paragraph("Original GPR scan image not provided.", small_note_style)
        )
        right_cell: Any = (
            _array_to_rl_image(processed_image)
            if processed_image is not None
            else Paragraph("Preprocessing was not executed for this scan.", small_note_style)
        )
        img_table = Table(
            [
                [
                    Paragraph("<b>Original GPR B-Scan</b>", small_note_style),
                    Paragraph("<b>Processed GPR B-Scan (OpenCV)</b>", small_note_style),
                ],
                [left_cell, right_cell],
            ],
            colWidths=[3.62 * inch, 3.62 * inch],
        )
        img_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(img_table)
        elements.append(Spacer(1, 8))

    if annotated_image is not None:
        elements.append(Paragraph("AI Utility Detection Overlay", section_style))
        det_table = Table(
            [[_array_to_rl_image(annotated_image, max_width=5.4 * inch, max_height=2.4 * inch)]],
            colWidths=[7.25 * inch],
        )
        det_table.setStyle(
            TableStyle(
                [
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(det_table)
        elements.append(Spacer(1, 8))

    # Detected Utilities, Depths, Positions & Safety Table
    elements.append(
        Paragraph("Detected Utilities, Depth Estimates & Excavation Safety Status", section_style)
    )

    table_data: list[list[Any]] = [
        ["ID", "Utility Category", "Confidence", "Position X (m)", "Est. Depth (m)", "Safety Status"]
    ]
    eval_by_id = {e["id"]: e for e in safety_assessment.get("evaluations", [])}
    status_styles: list[tuple[Any, ...]] = []

    for row_idx, u in enumerate(utilities, start=1):
        ev = eval_by_id.get(u["id"], {})
        risk = str(ev.get("risk_level", "N/A"))
        pos_str = str(u.get("horizontal_display") or f"{float(u.get('x_m', 0.0)):.2f} m")
        depth_str = str(u.get("depth_display") or f"{float(u.get('depth_m', 0.0)):.2f} m")
        table_data.append(
            [
                str(u.get("id", "")),
                str(u.get("label", "")),
                f"{float(u.get('confidence', 0.0)):.0%}",
                pos_str,
                depth_str,
                risk,
            ]
        )
        status_styles.append(("TEXTCOLOR", (5, row_idx), (5, row_idx), _status_color(risk)))
        status_styles.append(("FONTNAME", (5, row_idx), (5, row_idx), "Helvetica-Bold"))

    if len(table_data) == 1:
        table_data.append(["-", "No utilities detected", "-", "-", "-", overall_risk])

    util_table = Table(
        table_data,
        colWidths=[0.55 * inch, 1.65 * inch, 0.85 * inch, 1.35 * inch, 1.40 * inch, 1.45 * inch],
        repeatRows=1,
    )
    util_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2744")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (2, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                *status_styles,
            ]
        )
    )
    elements.append(util_table)

    if is_simulated or not is_calibrated:
        elements.append(Spacer(1, 8))
        notes = []
        if is_simulated:
            notes.append(
                "Detection labels and confidence scores marked as simulated were generated in "
                "demonstration mode without trained YOLO weights."
            )
        if not is_calibrated:
            notes.append(
                "Uncalibrated depth and horizontal position estimates are marked as Illustrative."
            )
        elements.append(Paragraph("<i>Note: " + " ".join(notes) + "</i>", small_note_style))

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    file_path.write_bytes(pdf_bytes)
    return pdf_bytes, str(file_path)
