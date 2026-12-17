"""Automated report generation module for exporting inspection summaries, maps, and safety recommendations."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_csv_report(utilities: list[dict[str, Any]]) -> bytes:
    """Export detected utility coordinates, depths, and risk data as UTF-8 CSV bytes."""
    df = pd.DataFrame(utilities)
    return df.to_csv(index=False).encode("utf-8")


def generate_pdf_report(
    scan_info: dict[str, Any],
    utilities: list[dict[str, Any]],
    safety_assessment: dict[str, Any],
    output_dir: Path | str = "outputs",
) -> tuple[bytes, str]:
    """Build a structured PDF engineering inspection report and save a copy in outputs/."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = out_path / f"gpr_safety_report_{timestamp}.pdf"

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, title="GPR Underground Utility Inspection Report")
    styles = getSampleStyleSheet()
    elements: list[Any] = []

    elements.append(
        Paragraph(
            "AI-Based Underground Utility Detection & Excavation Safety Report",
            styles["Title"],
        )
    )
    elements.append(Spacer(1, 10))

    meta_lines = [
        f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"<b>Project / Site:</b> {scan_info.get('site_name', 'Simulated GPR Site')}",
        f"<b>Scan File:</b> {scan_info.get('scan_name', 'Simulated B-Scan')}",
        f"<b>Soil Preset / Permittivity:</b> {scan_info.get('soil_type', 'Moist Soil')} "
        f"(er = {scan_info.get('dielectric_constant', 9.0)})",
        f"<b>Overall Excavation Risk:</b> {safety_assessment.get('overall_risk', 'NO DETECTED CONFLICT')}",
        f"<b>Safety Summary:</b> {safety_assessment.get('summary_message', '')}",
        f"<b>On-Site Verification Notice:</b> {safety_assessment.get('verification_warning', 'Professional on-site utility locating and physical verification are required before excavation.')}",
    ]
    for line in meta_lines:
        elements.append(Paragraph(line, styles["Normal"]))
        elements.append(Spacer(1, 4))

    elements.append(Spacer(1, 12))
    elements.append(Paragraph("Detected Subsurface Utilities & Clearance", styles["Heading2"]))
    elements.append(Spacer(1, 6))

    table_data = [["ID", "Utility Type", "X (m)", "Depth (m)", "Confidence", "Risk"]]
    eval_by_id = {e["id"]: e for e in safety_assessment.get("evaluations", [])}
    for u in utilities:
        ev = eval_by_id.get(u["id"], {})
        table_data.append(
            [
                str(u.get("id", "")),
                str(u.get("label", "")),
                f"{float(u.get('x_m', 0.0)):.2f}",
                f"{float(u.get('depth_m', 0.0)):.2f}",
                f"{float(u.get('confidence', 0.0)):.0%}",
                str(ev.get("risk_level", "N/A")),
            ]
        )

    if len(table_data) == 1:
        table_data.append(["-", "No utilities detected", "-", "-", "-", "SAFE"])

    table = Table(table_data, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2744")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                ("ALIGN", (2, 1), (-1, -1), "CENTER"),
            ]
        )
    )
    elements.append(table)

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    file_path.write_bytes(pdf_bytes)
    return pdf_bytes, str(file_path)
