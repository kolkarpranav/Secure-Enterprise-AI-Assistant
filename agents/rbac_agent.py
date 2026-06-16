"""
Secure Agentic AI — RBAC Agent
=================================
Filters retrieved documents based on the user's role.
Enforces Role-Based Access Control using config/roles.json.
"""

from tools.utils import get_allowed_departments


def rbac_agent(state: dict) -> dict:
    """Filter retrieved documents based on user's RBAC role.

    Compares each document's department/allowed_roles metadata
    against the user's role permissions. Only documents the user
    is authorized to see pass through.

    RBAC Rules:
    - HR → public + hr
    - Finance → public + finance
    - AI_ML → public + ai_ml
    - Executive → public + hr + finance + ai_ml + executive
    - Analytics → public + ai_ml
    - Cybersecurity → public + ai_ml

    Args:
        state: Current agent state containing:
            - role: User's RBAC role
            - retrieved_docs: Raw documents from retrieval agent

    Returns:
        Updated state with filtered_docs field.
    """
    role = state.get("role", "")
    retrieved_docs = state.get("retrieved_docs", [])

    if not retrieved_docs:
        return {
            **state,
            "filtered_docs": [],
        }

    # Get the departments this role can access
    allowed_departments = get_allowed_departments(role)

    filtered_docs = []
    for doc in retrieved_docs:
        metadata = doc.get("metadata", {})
        doc_department = metadata.get("department", "")
        doc_allowed_roles = metadata.get("allowed_roles", [])

        # A document passes RBAC if:
        # 1. The doc's department is in the user's allowed departments, OR
        # 2. The user's role is in the doc's allowed_roles list
        if doc_department in allowed_departments or role in doc_allowed_roles:
            filtered_docs.append(doc)

    return {
        **state,
        "filtered_docs": filtered_docs,
    }
