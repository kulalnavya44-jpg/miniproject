"""SQLite database persistence for GPR scan details, detections, utility categories, depths, and safety status."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("outputs") / "gpr_utility_system.db"

_SCANS_OPTIONAL_COLUMNS: dict[str, str] = {
    "saved_scan_path": "TEXT DEFAULT ''",
    "detector_backend": "TEXT DEFAULT 'Not specified'",
    "calibration_status": "TEXT DEFAULT 'Illustrative (Uncalibrated)'",
    "utility_categories": "TEXT DEFAULT ''",
    "max_depth_m": "REAL",
}


def _get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with foreign keys enabled and dict-like row access."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _ensure_scans_columns(conn: sqlite3.Connection) -> None:
    """Add any newly introduced columns to an existing scans table."""
    existing = {
        row["name"] for row in conn.execute("PRAGMA table_info(scans)").fetchall()
    }
    for col_name, col_def in _SCANS_OPTIONAL_COLUMNS.items():
        if col_name not in existing:
            conn.execute(f"ALTER TABLE scans ADD COLUMN {col_name} {col_def}")


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create scans and detected_utilities tables if they do not exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                site_name TEXT NOT NULL,
                scan_name TEXT NOT NULL,
                saved_scan_path TEXT DEFAULT '',
                soil_type TEXT NOT NULL,
                dielectric_constant REAL NOT NULL,
                scan_length_m REAL NOT NULL,
                time_window_ns REAL NOT NULL,
                calibration_status TEXT DEFAULT 'Illustrative (Uncalibrated)',
                detector_backend TEXT DEFAULT 'Not specified',
                planned_excavation_m REAL NOT NULL,
                utilities_count INTEGER NOT NULL,
                utility_categories TEXT DEFAULT '',
                avg_confidence REAL NOT NULL,
                min_depth_m REAL,
                max_depth_m REAL,
                risk_level TEXT NOT NULL,
                utilities_json TEXT NOT NULL,
                safety_json TEXT NOT NULL
            )
            """
        )
        _ensure_scans_columns(conn)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detected_utilities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scan_id INTEGER NOT NULL,
                utility_code TEXT NOT NULL,
                utility_category TEXT NOT NULL,
                confidence REAL NOT NULL,
                horizontal_x_m REAL NOT NULL,
                estimated_depth_m REAL NOT NULL,
                estimated_diameter_m REAL,
                two_way_time_ns REAL,
                is_simulated INTEGER NOT NULL DEFAULT 1,
                is_calibrated INTEGER NOT NULL DEFAULT 0,
                safety_status TEXT NOT NULL,
                recommendation TEXT DEFAULT '',
                FOREIGN KEY (scan_id) REFERENCES scans(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def _summarize_categories(utilities: list[dict[str, Any]]) -> str:
    """Format a compact utility category summary string."""
    if not utilities:
        return "None"
    counts = Counter(str(u.get("label", "Unknown")) for u in utilities)
    return ", ".join(f"{cat} ({cnt})" for cat, cnt in counts.items())


def save_scan_record(
    site_name: str,
    scan_name: str,
    soil_type: str,
    dielectric_constant: float,
    scan_length_m: float,
    time_window_ns: float,
    planned_excavation_m: float,
    utilities: list[dict[str, Any]],
    safety_assessment: dict[str, Any],
    saved_scan_path: str = "",
    detector_backend: str = "Not specified",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Persist scan metadata, detection results, utility categories, depths, and safety status."""
    init_db(db_path)
    utilities_count = len(utilities)
    avg_confidence = (
        sum(float(u.get("confidence", 0.0)) for u in utilities) / utilities_count
        if utilities_count > 0
        else 0.0
    )
    depths = [float(u["depth_m"]) for u in utilities if u.get("depth_m") is not None]
    min_depth_m = min(depths) if depths else None
    max_depth_m = max(depths) if depths else None

    is_calibrated = any(bool(u.get("is_calibrated", False)) for u in utilities)
    calibration_status = (
        "Calibrated" if is_calibrated else "Illustrative (Uncalibrated)"
    )
    category_summary = _summarize_categories(utilities)
    risk_level = str(safety_assessment.get("overall_risk", "NO DETECTED CONFLICT"))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    eval_by_id = {e["id"]: e for e in safety_assessment.get("evaluations", [])}

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scans (
                timestamp, site_name, scan_name, saved_scan_path, soil_type,
                dielectric_constant, scan_length_m, time_window_ns,
                calibration_status, detector_backend, planned_excavation_m,
                utilities_count, utility_categories, avg_confidence,
                min_depth_m, max_depth_m, risk_level, utilities_json, safety_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                site_name,
                scan_name,
                saved_scan_path,
                soil_type,
                float(dielectric_constant),
                float(scan_length_m),
                float(time_window_ns),
                calibration_status,
                detector_backend,
                float(planned_excavation_m),
                utilities_count,
                category_summary,
                round(avg_confidence, 4),
                round(min_depth_m, 3) if min_depth_m is not None else None,
                round(max_depth_m, 3) if max_depth_m is not None else None,
                risk_level,
                json.dumps(utilities),
                json.dumps(safety_assessment),
            ),
        )
        scan_id = int(cursor.lastrowid)

        for utility in utilities:
            uid = str(utility.get("id", ""))
            ev = eval_by_id.get(uid, {})
            conn.execute(
                """
                INSERT INTO detected_utilities (
                    scan_id, utility_code, utility_category, confidence,
                    horizontal_x_m, estimated_depth_m, estimated_diameter_m,
                    two_way_time_ns, is_simulated, is_calibrated,
                    safety_status, recommendation
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scan_id,
                    uid,
                    str(utility.get("label", "Unknown")),
                    float(utility.get("confidence", 0.0)),
                    float(utility.get("x_m", 0.0)),
                    float(utility.get("depth_m", 0.0)),
                    float(utility.get("estimated_diameter_m", 0.0)),
                    float(utility.get("two_way_time_ns", 0.0)),
                    1 if utility.get("is_simulated", True) else 0,
                    1 if utility.get("is_calibrated", False) else 0,
                    str(ev.get("risk_level", risk_level)),
                    str(ev.get("recommendation", "")),
                ),
            )

        conn.commit()
        return scan_id


def get_all_scans(
    risk_filter: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Fetch stored inspection records (optionally filtered by risk level) newest first."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        if risk_filter and risk_filter != "All":
            rows = conn.execute(
                "SELECT * FROM scans WHERE risk_level = ? ORDER BY id DESC",
                (risk_filter,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM scans ORDER BY id DESC").fetchall()

        records: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["utilities"] = json.loads(item.pop("utilities_json", "[]"))
            item["safety"] = json.loads(item.pop("safety_json", "{}"))
            child_rows = conn.execute(
                "SELECT * FROM detected_utilities WHERE scan_id = ? ORDER BY id ASC",
                (item["id"],),
            ).fetchall()
            item["utility_rows"] = [dict(c) for c in child_rows]
            records.append(item)
    return records


def get_scan_by_id(
    scan_id: int,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch a single scan record and its normalized utility rows by ID."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM scans WHERE id = ?", (int(scan_id),)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["utilities"] = json.loads(item.pop("utilities_json", "[]"))
        item["safety"] = json.loads(item.pop("safety_json", "{}"))
        child_rows = conn.execute(
            "SELECT * FROM detected_utilities WHERE scan_id = ? ORDER BY id ASC",
            (int(scan_id),),
        ).fetchall()
        item["utility_rows"] = [dict(c) for c in child_rows]
        return item


def get_dashboard_stats(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Compute aggregate KPI metrics for the Home dashboard cards."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(utilities_count), 0) AS total_utilities,
                COALESCE(AVG(NULLIF(avg_confidence, 0)), 0.0) AS mean_confidence,
                SUM(CASE WHEN risk_level IN ('HIGH RISK', 'CRITICAL') THEN 1 ELSE 0 END) AS critical_alerts,
                SUM(CASE WHEN risk_level = 'CAUTION' THEN 1 ELSE 0 END) AS caution_alerts,
                MIN(min_depth_m) AS shallowest_utility_m
            FROM scans
            """
        ).fetchone()

    return {
        "total_scans": int(row["total_scans"] or 0),
        "total_utilities": int(row["total_utilities"] or 0),
        "mean_confidence": float(row["mean_confidence"] or 0.0),
        "critical_alerts": int(row["critical_alerts"] or 0),
        "caution_alerts": int(row["caution_alerts"] or 0),
        "shallowest_utility_m": (
            float(row["shallowest_utility_m"])
            if row["shallowest_utility_m"] is not None
            else None
        ),
    }


def delete_scan_record(scan_id: int, db_path: Path | str = DEFAULT_DB_PATH) -> int:
    """Delete a single scan record (and cascading utility detections) by ID."""
    return delete_scan_records([scan_id], db_path=db_path)


def delete_scan_records(
    scan_ids: list[int],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Delete multiple selected scan records by ID and return deleted count."""
    if not scan_ids:
        return 0
    init_db(db_path)
    clean_ids = [int(sid) for sid in scan_ids]
    placeholders = ",".join("?" for _ in clean_ids)
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            f"DELETE FROM scans WHERE id IN ({placeholders})",
            clean_ids,
        )
        conn.commit()
        return int(cursor.rowcount)


def clear_history(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Delete all stored scan records and child detections."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM scans")
        conn.commit()
