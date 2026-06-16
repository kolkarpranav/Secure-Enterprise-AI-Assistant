"""
Secure Agentic AI — Logging & Monitoring
==========================================
Structured JSON logging for all agent interactions.
Captures timestamp, user, query, results, and latency.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from tools.utils import get_project_root, ensure_dir


def log_event(
    user_id: int | str,
    role: str,
    query: str,
    docs_retrieved: int = 0,
    docs_filtered: int = 0,
    status: str = "allowed",
    reason: str = "",
    latency_ms: float = 0.0,
    log_file: Optional[str | Path] = None,
) -> dict:
    """Log a structured event to the system log file.

    Creates a JSON-formatted log entry with all relevant details
    about the interaction.

    Args:
        user_id: Employee ID of the user.
        role: RBAC role of the user.
        query: The user's original query.
        docs_retrieved: Number of documents retrieved from FAISS.
        docs_filtered: Number of documents after RBAC filtering.
        status: "allowed" or "blocked".
        reason: Reason if blocked.
        latency_ms: Total processing time in milliseconds.
        log_file: Path to the log file. Defaults to logs/system_logs.json.

    Returns:
        The log entry dictionary.
    """
    if log_file is None:
        log_dir = get_project_root() / "logs"
        ensure_dir(log_dir)
        log_file = log_dir / "system_logs.json"
    else:
        log_file = Path(log_file)
        ensure_dir(log_file.parent)

    # Build the log entry
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_id": str(user_id),
        "role": role,
        "query": query[:500],  # Truncate very long queries
        "docs_retrieved": docs_retrieved,
        "docs_filtered": docs_filtered,
        "status": status,
        "reason": reason,
        "latency_ms": round(latency_ms, 2),
    }

    # Append to log file (JSON lines format)
    _append_log(log_file, log_entry)

    return log_entry


def _append_log(log_file: Path, entry: dict) -> None:
    """Append a log entry to the log file.

    Uses JSON-lines format: one JSON object per line,
    wrapped in an array for valid JSON.
    """
    # Read existing logs
    existing_logs = []
    if log_file.exists():
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    existing_logs = json.loads(content)
        except (json.JSONDecodeError, IOError):
            existing_logs = []

    # Append new entry
    existing_logs.append(entry)

    # Write back
    with open(log_file, "w", encoding="utf-8") as f:
        json.dump(existing_logs, f, indent=2, ensure_ascii=False)


def get_recent_logs(count: int = 50, log_file: Optional[str | Path] = None) -> list[dict]:
    """Retrieve the most recent log entries.

    Args:
        count: Number of recent entries to return.
        log_file: Path to the log file.

    Returns:
        List of log entry dictionaries, most recent first.
    """
    if log_file is None:
        log_file = get_project_root() / "logs" / "system_logs.json"
    else:
        log_file = Path(log_file)

    if not log_file.exists():
        return []

    try:
        with open(log_file, "r", encoding="utf-8") as f:
            logs = json.load(f)
    except (json.JSONDecodeError, IOError):
        return []

    # Return most recent entries
    return logs[-count:][::-1]


class LatencyTimer:
    """Context manager for measuring operation latency.

    Usage:
        with LatencyTimer() as timer:
            # do work
        print(timer.elapsed_ms)
    """

    def __init__(self):
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.end_time = time.perf_counter()
        self.elapsed_ms = (self.end_time - self.start_time) * 1000
