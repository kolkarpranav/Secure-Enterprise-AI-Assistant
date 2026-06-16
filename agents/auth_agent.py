"""
Secure Agentic AI — Auth Agent
================================
Validates the user's identity and role before any processing.
First node in the LangGraph pipeline.
"""

from tools.user_auth import authenticate_user


def auth_agent(state: dict) -> dict:
    """Validate user authentication and set role in state.

    Checks that the user dictionary in state has a valid employee_id,
    verifies it against the employee database, and sets the role.

    Args:
        state: Current agent state containing at minimum:
            - user: dict with "employee_id"

    Returns:
        Updated state with validated user and role fields.
    """
    user = state.get("user", {})
    employee_id = user.get("employee_id")

    if not employee_id:
        return {
            **state,
            "guardrail_status": "blocked",
            "guardrail_reason": "No employee ID provided. Authentication failed.",
            "final_answer": "❌ Authentication failed. Please provide a valid Employee ID.",
        }

    try:
        # Authenticate against employee database
        validated_user = authenticate_user(employee_id)

        return {
            **state,
            "user": validated_user,
            "role": validated_user["role"],
        }

    except ValueError as e:
        return {
            **state,
            "guardrail_status": "blocked",
            "guardrail_reason": f"Authentication error: {str(e)}",
            "final_answer": f"❌ {str(e)}",
        }
    except Exception as e:
        return {
            **state,
            "guardrail_status": "blocked",
            "guardrail_reason": f"System error during authentication: {str(e)}",
            "final_answer": "❌ An error occurred during authentication. Please try again.",
        }
