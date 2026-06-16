"""
Secure Agentic AI — LangGraph Workflow
========================================
Defines the multi-agent pipeline using LangGraph StateGraph.
Orchestrates: Auth → Planner → Retrieval → RBAC → Guardrails → Response → Monitor
"""

from typing import TypedDict
from langgraph.graph import StateGraph, END

from agents.auth_agent import auth_agent
from agents.planner_agent import planner_agent
from agents.retrieval_agent import retrieval_agent
from agents.rbac_agent import rbac_agent
from agents.guardrails_agent import guardrails_agent
from agents.response_agent import response_agent
from agents.monitor_agent import monitor_agent


# ──────────────────────────────────────────────
# Agent State Schema
# ──────────────────────────────────────────────
class AgentState(TypedDict, total=False):
    """State object passed through the LangGraph pipeline.

    Each agent reads from and writes to this shared state.
    """
    # User identity
    user: dict              # {"employee_id", "name", "role", "department", "email"}
    role: str               # RBAC role: "HR" | "Finance" | "AI_ML" | "Executive" | ...

    # Query processing
    query: str              # User's original question
    query_intent: str       # Classified intent from planner agent

    # Document pipeline
    retrieved_docs: list    # Raw documents from FAISS retrieval
    filtered_docs: list     # Documents after RBAC filtering

    # Security
    guardrail_status: str   # "allowed" | "blocked"
    guardrail_reason: str   # Reason if blocked

    # Output
    final_answer: str       # Final response to the user

    # Monitoring
    logs: list              # Accumulated log entries
    latency_ms: float       # Total processing time


# ──────────────────────────────────────────────
# Conditional Routing
# ──────────────────────────────────────────────
def _should_respond(state: dict) -> str:
    """Determine if the pipeline should generate a response or skip to monitoring.

    After guardrails, if the query is blocked, we skip the response
    agent and go directly to the monitor agent.

    Args:
        state: Current agent state.

    Returns:
        "respond" if allowed, "skip" if blocked.
    """
    if state.get("guardrail_status") == "blocked":
        return "skip"
    return "respond"


def _auth_check(state: dict) -> str:
    """Check if authentication passed before continuing.

    Args:
        state: Current agent state.

    Returns:
        "continue" if auth passed, "blocked" if auth failed.
    """
    if state.get("guardrail_status") == "blocked":
        return "blocked"
    return "continue"


# ──────────────────────────────────────────────
# Graph Construction
# ──────────────────────────────────────────────
def build_graph() -> StateGraph:
    """Build and compile the LangGraph multi-agent workflow.

    Pipeline:
        auth_agent
            ├── [blocked] → monitor_agent → END
            └── [continue] → planner_agent → retrieval_agent → rbac_agent
                             → guardrails_agent
                                 ├── [blocked/skip] → monitor_agent → END
                                 └── [allowed/respond] → response_agent → monitor_agent → END

    Returns:
        Compiled LangGraph StateGraph ready for invocation.
    """
    # Initialize the graph with our state schema
    workflow = StateGraph(AgentState)

    # ── Add Nodes ──
    workflow.add_node("auth", auth_agent)
    workflow.add_node("planner", planner_agent)
    workflow.add_node("retrieval", retrieval_agent)
    workflow.add_node("rbac", rbac_agent)
    workflow.add_node("guardrails", guardrails_agent)
    workflow.add_node("response", response_agent)
    workflow.add_node("monitor", monitor_agent)

    # ── Set Entry Point ──
    workflow.set_entry_point("auth")

    # ── Add Edges ──

    # After auth: check if authentication passed
    workflow.add_conditional_edges(
        "auth",
        _auth_check,
        {
            "continue": "planner",
            "blocked": "monitor",
        },
    )

    # Planner → Retrieval → RBAC → Guardrails (linear flow)
    workflow.add_edge("planner", "retrieval")
    workflow.add_edge("retrieval", "rbac")
    workflow.add_edge("rbac", "guardrails")

    # After guardrails: conditional — respond or skip
    workflow.add_conditional_edges(
        "guardrails",
        _should_respond,
        {
            "respond": "response",
            "skip": "monitor",
        },
    )

    # Response → Monitor → END
    workflow.add_edge("response", "monitor")
    workflow.add_edge("monitor", END)

    # ── Compile ──
    compiled_graph = workflow.compile()

    return compiled_graph


def run_pipeline(
    user: dict,
    query: str,
    latency_ms: float = 0.0,
) -> dict:
    """Execute the full multi-agent pipeline for a user query.

    Convenience function that initializes state and runs the graph.

    Args:
        user: User dictionary from authentication.
        query: The user's question.
        latency_ms: Pre-measured latency (if any).

    Returns:
        Final state dictionary with all processing results.
    """
    graph = build_graph()

    initial_state: AgentState = {
        "user": user,
        "role": user.get("role", ""),
        "query": query,
        "query_intent": "",
        "retrieved_docs": [],
        "filtered_docs": [],
        "guardrail_status": "",
        "guardrail_reason": "",
        "final_answer": "",
        "logs": [],
        "latency_ms": latency_ms,
    }

    # Run the graph
    final_state = graph.invoke(initial_state)

    return final_state
