"""
Secure Agentic AI — Utility Functions
======================================
Common helper functions used across the project.
"""

import os
import json
from pathlib import Path
from typing import Any


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).parent.parent.resolve()


def load_json(file_path: str | Path) -> Any:
    """Load and parse a JSON file.

    Args:
        file_path: Absolute or relative path to the JSON file.

    Returns:
        Parsed JSON content (dict, list, etc.)

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"JSON file not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_role_config() -> dict:
    """Load the role-to-department access mapping from config/roles.json.

    Returns:
        Dictionary mapping role names to lists of accessible department folders.
        Example: {"HR": ["public", "hr"], "Executive": ["public", "hr", "finance", ...]}
    """
    config_path = get_project_root() / "config" / "roles.json"
    return load_json(config_path)


def get_access_rules() -> dict:
    """Load the guardrails access rules from config/access_rules.json.

    Returns:
        Dictionary with prompt injection patterns, sensitive keywords, etc.
    """
    config_path = get_project_root() / "config" / "access_rules.json"
    return load_json(config_path)


def get_allowed_departments(role: str) -> list[str]:
    """Get the list of department folders a role can access.

    Args:
        role: Employee role (e.g., "HR", "Finance", "AI_ML", "Executive")

    Returns:
        List of folder names the role has access to.
    """
    role_config = get_role_config()
    return role_config.get(role, ["public"])


def ensure_dir(dir_path: str | Path) -> Path:
    """Ensure a directory exists, creating it if necessary.

    Args:
        dir_path: Path to the directory.

    Returns:
        The resolved Path object.
    """
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path
