"""
Secure Agentic AI — User Authentication
==========================================
Authenticates employees by employee_id using the employee dataset.
Returns user profile with role information for RBAC.
"""

import json
from pathlib import Path
from typing import Optional

from tools.utils import get_project_root


# ──────────────────────────────────────────────
# Employee Database (loaded once, cached)
# ──────────────────────────────────────────────
_employee_cache: Optional[list[dict]] = None


def _load_employee_data() -> list[dict]:
    """Load the employee dataset from data/hr/Employee_data1.json.

    Returns:
        List of employee record dictionaries.

    Raises:
        FileNotFoundError: If the employee data file is not found.
    """
    global _employee_cache

    if _employee_cache is not None:
        return _employee_cache

    employee_file = get_project_root() / "data" / "hr" / "Employee_data1.json"

    if not employee_file.exists():
        raise FileNotFoundError(
            f"Employee database not found at: {employee_file}. "
            "Ensure the data files are properly placed."
        )

    with open(employee_file, "r", encoding="utf-8") as f:
        _employee_cache = json.load(f)

    return _employee_cache


def authenticate_user(employee_id: int | str) -> dict:
    """Authenticate an employee by their employee_id.

    Looks up the employee in the dataset and returns their profile
    with role information needed for RBAC.

    Args:
        employee_id: The employee's unique identifier (int or string).

    Returns:
        Dictionary with keys:
        - employee_id (int)
        - name (str)
        - role (str): The department/role for RBAC
        - department (str): Original department from data
        - email (str)

    Raises:
        ValueError: If the employee_id is invalid or not found.
    """
    # Normalize to int
    try:
        emp_id = int(employee_id)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid employee ID: '{employee_id}'. Must be a number.")

    if emp_id <= 0:
        raise ValueError(f"Invalid employee ID: {emp_id}. Must be a positive number.")

    employees = _load_employee_data()

    # Search for the employee
    for emp in employees:
        if emp.get("Employee_id") == emp_id:
            department = emp.get("Department", "Unknown")
            name = emp.get("Name", "Unknown")

            # Map department to RBAC role
            rbac_role = _map_department_to_role(department)

            return {
                "employee_id": emp_id,
                "name": name,
                "role": rbac_role,
                "department": department,
                "email": emp.get("Email", ""),
            }

    raise ValueError(
        f"Employee ID {emp_id} not found. Please check your credentials."
    )


def _map_department_to_role(department: str) -> str:
    """Map an employee's department to an RBAC role.

    The employee dataset has departments: HR, Finance, AI_ML,
    Executive, Analytics, Cybersecurity. We map them to our
    RBAC roles.

    Args:
        department: Raw department string from employee data.

    Returns:
        RBAC role string.
    """
    department_role_map = {
        "HR": "HR",
        "Finance": "Finance",
        "AI_ML": "AI_ML",
        "Executive": "Executive",
        "Analytics": "Analytics",
        "Cybersecurity": "Cybersecurity",
    }

    return department_role_map.get(department, "HR")  # Default to most restricted


def get_employee_count() -> int:
    """Get the total number of employees in the database.

    Returns:
        Total employee count.
    """
    employees = _load_employee_data()
    return len(employees)


def clear_cache() -> None:
    """Clear the cached employee data (useful for testing)."""
    global _employee_cache
    _employee_cache = None
