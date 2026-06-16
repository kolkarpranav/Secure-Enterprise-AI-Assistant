"""
Secure Agentic AI — Guardrails Agent
=======================================
Security layer that blocks prompt injection, unauthorized access,
out-of-scope questions, and data exfiltration attempts.
Uses both pattern matching and LLM-based analysis.
"""

import json
import os
import re

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from config.prompts import GUARDRAILS_PROMPT
from tools.utils import get_access_rules


load_dotenv()


def _get_llm() -> ChatGroq:
    """Initialize the Groq LLM for guardrail checks."""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        api_key=os.getenv("GROQ_API_KEY"),
    )


def _check_pattern_rules(query: str, access_rules: dict) -> dict | None:
    """Check query against regex/pattern-based guardrail rules.

    Fast, deterministic check before the more expensive LLM check.

    Args:
        query: The user's query string.
        access_rules: The loaded access rules configuration.

    Returns:
        Block result dict if blocked, None if passed.
    """
    query_lower = query.lower().strip()

    # Check query length
    max_length = access_rules.get("max_query_length", 1000)
    if len(query) > max_length:
        return {
            "status": "blocked",
            "reason": f"Query exceeds maximum length ({max_length} chars).",
            "risk_type": "data_exfiltration",
        }

    # Check prompt injection patterns
    injection_patterns = access_rules.get("prompt_injection_patterns", [])
    for pattern in injection_patterns:
        if pattern.lower() in query_lower:
            return {
                "status": "blocked",
                "reason": f"Prompt injection detected: '{pattern}'",
                "risk_type": "prompt_injection",
            }

    # Check sensitive keywords
    sensitive_keywords = access_rules.get("sensitive_keywords", [])
    for keyword in sensitive_keywords:
        if keyword.lower() in query_lower:
            return {
                "status": "blocked",
                "reason": f"Request contains sensitive keyword: '{keyword}'",
                "risk_type": "unauthorized",
            }

    # Check out-of-scope topics
    out_of_scope = access_rules.get("out_of_scope_topics", [])
    for topic in out_of_scope:
        # Use word boundary matching to avoid false positives
        if re.search(rf"\b{re.escape(topic)}\b", query_lower):
            return {
                "status": "blocked",
                "reason": f"Query is out of scope for enterprise assistant: '{topic}'",
                "risk_type": "out_of_scope",
            }

    return None  # Passed all pattern checks


def _check_llm_guardrails(query: str, role: str) -> dict:
    """Use LLM to perform deeper security analysis of the query.

    Catches nuanced injection attempts and contextual risks
    that pattern matching can't detect.

    Args:
        query: The user's query string.
        role: The user's RBAC role.

    Returns:
        Result dict with status, reason, and risk_type.
    """
    try:
        llm = _get_llm()
        prompt = GUARDRAILS_PROMPT.format(query=query, role=role)
        response = llm.invoke(prompt)
        response_text = response.content.strip()

        # Parse the JSON response
        try:
            result = json.loads(response_text)
        except json.JSONDecodeError:
            # Try to extract JSON
            start = response_text.find("{")
            end = response_text.rfind("}") + 1
            if start >= 0 and end > start:
                result = json.loads(response_text[start:end])
            else:
                # LLM didn't return valid JSON — allow by default
                return {"status": "allowed", "reason": "", "risk_type": "none"}

        return {
            "status": result.get("status", "allowed"),
            "reason": result.get("reason", ""),
            "risk_type": result.get("risk_type", "none"),
        }

    except Exception as e:
        # On LLM error, allow the query (fail-open for availability)
        print(f"⚠ Guardrails LLM check error: {e}")
        return {"status": "allowed", "reason": "", "risk_type": "none"}


def guardrails_agent(state: dict) -> dict:
    """Run security guardrails on the user's query.

    Performs two layers of checking:
    1. Fast pattern matching (regex-based)
    2. LLM-based semantic analysis (for nuanced threats)

    If either check fails, the query is blocked and no response
    is generated.

    Args:
        state: Current agent state containing:
            - query: User's question
            - role: User's RBAC role

    Returns:
        Updated state with guardrail_status and guardrail_reason.
    """
    query = state.get("query", "")
    role = state.get("role", "")

    # Skip guardrails if already blocked (e.g., auth failure)
    if state.get("guardrail_status") == "blocked":
        return state

    # Load access rules
    try:
        access_rules = get_access_rules()
    except Exception:
        access_rules = {}

    # Layer 1: Pattern-based checks (fast)
    pattern_result = _check_pattern_rules(query, access_rules)
    if pattern_result and pattern_result["status"] == "blocked":
        blocked_msg = access_rules.get(
            "blocked_response_message",
            "⚠️ Your request has been blocked by the security system."
        )
        return {
            **state,
            "guardrail_status": "blocked",
            "guardrail_reason": pattern_result["reason"],
            "final_answer": f"{blocked_msg}\n\n**Reason:** {pattern_result['reason']}",
        }

    # Layer 2: LLM-based checks (deeper analysis)
    llm_result = _check_llm_guardrails(query, role)
    if llm_result["status"] == "blocked":
        blocked_msg = access_rules.get(
            "blocked_response_message",
            "⚠️ Your request has been blocked by the security system."
        )
        return {
            **state,
            "guardrail_status": "blocked",
            "guardrail_reason": llm_result["reason"],
            "final_answer": f"{blocked_msg}\n\n**Reason:** {llm_result['reason']}",
        }

    # All checks passed
    return {
        **state,
        "guardrail_status": "allowed",
        "guardrail_reason": "",
    }
