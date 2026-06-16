"""
Secure Agentic AI — Response Agent
=====================================
Generates the final answer using the Groq LLM (Llama 3).
Only uses authorized, RBAC-filtered context documents.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from config.prompts import RESPONSE_PROMPT
from tools.utils import get_allowed_departments


load_dotenv()


def _get_llm() -> ChatGroq:
    """Initialize the Groq LLM for response generation."""
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        api_key=os.getenv("GROQ_API_KEY"),
        max_tokens=2048,
    )


def _format_context(filtered_docs: list[dict]) -> str:
    """Format filtered documents into a context string for the LLM.

    Args:
        filtered_docs: List of RBAC-approved document dicts.

    Returns:
        Formatted context string with document sources.
    """
    if not filtered_docs:
        return "No authorized documents found for this query."

    context_parts = []
    for i, doc in enumerate(filtered_docs[:10], 1):  # Limit to top 10 docs
        content = doc.get("content", "")
        metadata = doc.get("metadata", {})
        source = metadata.get("source", "unknown")
        department = metadata.get("department", "unknown")

        context_parts.append(
            f"[Document {i}] Source: {source} | Department: {department}\n{content}"
        )

    return "\n\n".join(context_parts)


def response_agent(state: dict) -> dict:
    """Generate the final response using filtered context and LLM.

    Takes the RBAC-filtered documents and uses the Groq LLM
    to generate a grounded, accurate answer. The system prompt
    enforces context-only answering and security constraints.

    Args:
        state: Current agent state containing:
            - query: User's question
            - role: User's RBAC role
            - filtered_docs: RBAC-approved documents

    Returns:
        Updated state with final_answer field.
    """
    # Skip if already blocked by guardrails
    if state.get("guardrail_status") == "blocked":
        return state

    query = state.get("query", "")
    role = state.get("role", "")
    filtered_docs = state.get("filtered_docs", [])

    # Get allowed departments for prompt context
    allowed_departments = get_allowed_departments(role)

    # Format the context
    context = _format_context(filtered_docs)

    try:
        llm = _get_llm()

        prompt = RESPONSE_PROMPT.format(
            role=role,
            allowed_departments=", ".join(allowed_departments),
            context=context,
            query=query,
        )

        response = llm.invoke(prompt)
        answer = response.content.strip()

        # Add source attribution footer
        if filtered_docs:
            sources = set()
            for doc in filtered_docs[:10]:
                meta = doc.get("metadata", {})
                src = meta.get("source", "")
                dept = meta.get("department", "")
                if src:
                    sources.add(f"{src} ({dept})")

            if sources:
                answer += "\n\n---\n📄 **Sources:** " + ", ".join(sorted(sources))

        return {
            **state,
            "final_answer": answer,
        }

    except Exception as e:
        print(f"⚠ Response agent error: {e}")
        return {
            **state,
            "final_answer": (
                "I apologize, but I encountered an error while generating the response. "
                "Please try again in a moment."
            ),
        }
