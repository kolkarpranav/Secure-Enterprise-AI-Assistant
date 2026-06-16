"""
Secure Agentic AI — Planner Agent
====================================
Analyzes user query intent using the LLM.
Classifies queries to determine which data sources to search.
"""

import json
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from config.prompts import PLANNER_PROMPT


# Load environment variables
load_dotenv()


def _get_llm() -> ChatGroq:
    """Initialize the Groq LLM for planning."""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        api_key=os.getenv("GROQ_API_KEY"),
    )


def planner_agent(state: dict) -> dict:
    """Classify query intent and plan the retrieval strategy.

    Uses the LLM to understand what the user is asking about
    and which data domains are relevant.

    Args:
        state: Current agent state containing:
            - query: User's question
            - role: User's RBAC role

    Returns:
        Updated state with query_intent field.
    """
    query = state.get("query", "")
    role = state.get("role", "Unknown")

    if not query.strip():
        return {
            **state,
            "query_intent": "General",
        }

    try:
        llm = _get_llm()

        prompt = PLANNER_PROMPT.format(query=query, role=role)
        response = llm.invoke(prompt)
        response_text = response.content.strip()

        # Parse the JSON response
        intent_data = _parse_intent(response_text)
        intent = intent_data.get("intent", "General")

        return {
            **state,
            "query_intent": intent,
        }

    except Exception as e:
        # Fallback: default to General intent on error
        print(f"⚠ Planner agent error: {e}")
        return {
            **state,
            "query_intent": "General",
        }


def _parse_intent(response_text: str) -> dict:
    """Parse the LLM's intent classification response.

    Handles cases where the LLM returns JSON with extra text.

    Args:
        response_text: Raw LLM response string.

    Returns:
        Parsed intent dictionary with "intent" key.
    """
    # Try direct JSON parse first
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    # Try to extract JSON from the response
    try:
        start = response_text.find("{")
        end = response_text.rfind("}") + 1
        if start >= 0 and end > start:
            json_str = response_text[start:end]
            return json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: try keyword matching
    response_lower = response_text.lower()
    if "hr" in response_lower:
        return {"intent": "HR"}
    elif "finance" in response_lower:
        return {"intent": "Finance"}
    elif "ai" in response_lower or "ml" in response_lower:
        return {"intent": "AI_ML"}
    elif "executive" in response_lower:
        return {"intent": "Executive"}
    elif "sensitive" in response_lower:
        return {"intent": "Sensitive"}

    return {"intent": "General"}
