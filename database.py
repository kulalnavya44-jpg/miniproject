"""Database initialization, schema management, and persistence utilities for scan records, detections, and safety logs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("outputs") / "gpr_utility_system.db"


def _get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection with row access by column name."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create database tables if they do not already exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                site_name TEXT NOT NULL,
                scan_name TEXT NOT NULL,
                soil_type TEXT NOT NULL,
                dielectric_constant REAL NOT NULL,
                scan_length_m REAL NOT NULL,
                time_window_ns REAL NOT NULL,
                planned_excavation_m REAL NOT NULL,
                utilities_count INTEGER NOT NULL,
                avg_confidence REAL NOT NULL,
                min_depth_m REAL,
                risk_level TEXT NOT NULL,
                utilities_json TEXT NOT NULL,
                safety_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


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
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Persist a completed GPR inspection run and return its record ID."""
    init_db(db_path)
    utilities_count = len(utilities)
    avg_confidence = (
        sum(float(u.get("confidence", 0.0)) for u in utilities) / utilities_count
        if utilities_count > 0
        else 0.0
    )
    depths = [float(u["depth_m"]) for u in utilities if u.get("depth_m") is not None]
    min_depth_m = min(depths) if depths else None
    risk_level = str(safety_assessment.get("overall_risk", "SAFE"))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scans (
                timestamp, site_name, scan_name, soil_type, dielectric_constant,
                scan_length_m, time_window_ns, planned_excavation_m,
                utilities_count, avg_confidence, min_depth_m, risk_level,
                utilities_json, safety_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                site_name,
                scan_name,
                soil_type,
                float(dielectric_constant),
                float(scan_length_m),
                float(time_window_ns),
                float(planned_excavation_m),
                utilities_count,
                round(avg_confidence, 4),
                round(min_depth_m, 3) if min_depth_m is not None else None,
                risk_level,
                json.dumps(utilities),
                json.dumps(safety_assessment),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def get_all_scans(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Fetch all logged inspection records ordered from newest to oldest."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        rows = conn.execute("SELECT * FROM scans ORDER BY id DESC").fetchall()

    records: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["utilities"] = json.loads(item.pop("utilities_json", "[]"))
        item["safety"] = json.loads(item.pop("safety_json", "{}"))
        records.append(item)
    return records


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


def delete_scan_record(scan_id: int, db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Delete a single scan record by ID."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM scans WHERE id = ?", (int(scan_id),))
        conn.commit()


def clear_history(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Delete all stored scan records."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        conn.execute("DELETE FROM scans")
        conn.commit()
