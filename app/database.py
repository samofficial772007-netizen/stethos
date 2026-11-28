"""SQLite persistence for Stethos analysis history and alerts.

The database is a single local file, ignored by Git. Each operation opens its
own short-lived connection, which is safe for the threadpool FastAPI uses for
synchronous endpoints.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "stethos.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    duration_seconds REAL NOT NULL,
    machine_type TEXT,
    health_score REAL,
    status TEXT NOT NULL,
    anomaly_score REAL,
    model_name TEXT,
    features_json TEXT NOT NULL,
    analysis_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_analyses_created_at
    ON analyses(created_at);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    acknowledged INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY(analysis_id) REFERENCES analyses(id)
);

CREATE INDEX IF NOT EXISTS idx_alerts_acknowledged
    ON alerts(acknowledged);
"""


def get_db_path() -> Path:
    """Allow tests and deployments to override the database location."""
    return Path(os.environ.get("STETHOS_DB_PATH", DEFAULT_DB_PATH))


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    path = get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_db() -> None:
    with connect() as connection:
        connection.executescript(SCHEMA)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_analysis(
    *,
    filename: str,
    size_bytes: int,
    duration_seconds: float,
    machine_type: str | None,
    health_score: float | None,
    status: str,
    anomaly_score: float | None,
    model_name: str | None,
    features: dict,
    analysis: dict,
) -> int:
    with connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO analyses (
                created_at, filename, size_bytes, duration_seconds,
                machine_type, health_score, status, anomaly_score,
                model_name, features_json, analysis_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                utc_now(),
                filename,
                size_bytes,
                duration_seconds,
                machine_type,
                health_score,
                status,
                anomaly_score,
                model_name,
                json.dumps(features),
                json.dumps(analysis),
            ),
        )
        return int(cursor.lastrowid)


def list_analyses(limit: int = 20) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT id, created_at, filename, duration_seconds, machine_type,
                   health_score, status, anomaly_score, model_name
            FROM analyses
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def create_alert(analysis_id: int, level: str, message: str) -> int:
    with connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO alerts (analysis_id, created_at, level, message, acknowledged)
            VALUES (?, ?, ?, ?, 0)
            """,
            (analysis_id, utc_now(), level, message),
        )
        return int(cursor.lastrowid)


def list_alerts(
    limit: int = 20,
    unacknowledged_only: bool = False,
) -> list[dict]:
    query = """
        SELECT alerts.id, alerts.analysis_id, alerts.created_at, alerts.level,
               alerts.message, alerts.acknowledged, analyses.filename
        FROM alerts
        JOIN analyses ON analyses.id = alerts.analysis_id
    """
    parameters: list = []

    if unacknowledged_only:
        query += " WHERE alerts.acknowledged = 0"

    query += " ORDER BY alerts.id DESC LIMIT ?"
    parameters.append(limit)

    with connect() as connection:
        rows = connection.execute(query, parameters).fetchall()

    items = []
    for row in rows:
        item = dict(row)
        item["acknowledged"] = bool(item["acknowledged"])
        items.append(item)

    return items


def acknowledge_alert(alert_id: int) -> bool:
    with connect() as connection:
        cursor = connection.execute(
            "UPDATE alerts SET acknowledged = 1 WHERE id = ?",
            (alert_id,),
        )
        return cursor.rowcount > 0
