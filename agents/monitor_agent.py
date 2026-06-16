"""
Secure Agentic AI — Monitor Agent
====================================
Logs all interaction details for auditing and monitoring.
Final node in the LangGraph pipeline.
"""

from tools.logger import log_event


def monitor_agent(state: dict) -> dict:
    """Log the complete interaction for monitoring and auditing.

    Captures all relevant details about the query processing:
    - User identity and role
    - Query text
    - Number of documents retrieved and filtered
    - Whether the query was allowed or blocked
    - Processing latency

    This is always the FINAL node in the pipeline.

    Args:
        state: Current agent state with all processing results.

    Returns:
        Updated state with logs field appended.
    """
    user = state.get("user", {})
    role = state.get("role", "Unknown")
    query = state.get("query", "")
    retrieved_docs = state.get("retrieved_docs", [])
    filtered_docs = state.get("filtered_docs", [])
    guardrail_status = state.get("guardrail_status", "allowed")
    guardrail_reason = state.get("guardrail_reason", "")
    latency_ms = state.get("latency_ms", 0.0)

    # Build the log entry
    try:
        log_entry = log_event(
            user_id=user.get("employee_id", "unknown"),
            role=role,
            query=query,
            docs_retrieved=len(retrieved_docs),
            docs_filtered=len(filtered_docs),
            status=guardrail_status,
            reason=guardrail_reason,
            latency_ms=latency_ms,
        )
    except Exception as e:
        print(f"⚠ Monitor agent logging error: {e}")
        log_entry = {"error": str(e)}

    # Append to the logs list in state
    existing_logs = state.get("logs", [])
    existing_logs.append(log_entry)

    return {
        **state,
        "logs": existing_logs,
    }
