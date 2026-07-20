from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class TaskStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute(
            """CREATE TABLE IF NOT EXISTS task_result (
                task_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                result_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        self.connection.commit()

    def get(self, task_id: str) -> dict[str, Any] | None:
        row = self.connection.execute("SELECT result_json FROM task_result WHERE task_id = ?", (task_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, task_id: str, status: str, result: dict[str, Any]) -> None:
        self.connection.execute(
            """INSERT INTO task_result(task_id, status, result_json, updated_at)
               VALUES (?, ?, ?, CURRENT_TIMESTAMP)
               ON CONFLICT(task_id) DO UPDATE SET status=excluded.status, result_json=excluded.result_json, updated_at=CURRENT_TIMESTAMP""",
            (task_id, status, json.dumps(result, ensure_ascii=False, default=str)),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()
