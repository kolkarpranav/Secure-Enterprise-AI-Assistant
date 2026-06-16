"""
Secure Agentic AI — Streamlit Application
=============================================
Professional enterprise AI assistant UI with login, chat, and RBAC.

Run with: streamlit run app.py
"""

import os
import sys
import time

import streamlit as st

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

from tools.user_auth import authenticate_user, get_employee_count
from tools.vectorstore import build_index, load_index, index_exists
from tools.loader import load_all_documents
from tools.logger import LatencyTimer, get_recent_logs
from agents.retrieval_agent import set_vectorstore
from graph import run_pipeline


# Load environment variables
load_dotenv()


# ──────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Secure AI Assistant — DataNova AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ──────────────────────────────────────────────
# Custom CSS for Professional Styling
# ──────────────────────────────────────────────
def load_custom_css():
    """Inject custom CSS for a premium enterprise look."""
    st.markdown("""
    <style>
        /* ── Global ── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        .stApp {
            font-family: 'Inter', sans-serif;
        }

        /* ── Login Card ── */
        .login-container {
            max-width: 440px;
            margin: 80px auto;
            padding: 48px 40px;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            border: 1px solid rgba(255, 255, 255, 0.08);
        }

        .login-title {
            text-align: center;
            font-size: 28px;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 8px;
        }

        .login-subtitle {
            text-align: center;
            font-size: 14px;
            color: #8892b0;
            margin-bottom: 32px;
        }

        .login-logo {
            text-align: center;
            font-size: 48px;
            margin-bottom: 16px;
        }

        /* ── Sidebar ── */
        .sidebar-profile {
            padding: 20px;
            background: linear-gradient(135deg, #0f3460 0%, #16213e 100%);
            border-radius: 16px;
            margin-bottom: 20px;
            border: 1px solid rgba(255, 255, 255, 0.08);
        }

        .profile-name {
            font-size: 18px;
            font-weight: 600;
            color: #ffffff;
            margin-bottom: 4px;
        }

        .profile-id {
            font-size: 13px;
            color: #8892b0;
            margin-bottom: 12px;
        }

        .role-badge {
            display: inline-block;
            padding: 6px 16px;
            border-radius: 20px;
            font-size: 13px;
            font-weight: 600;
            letter-spacing: 0.5px;
        }

        .role-HR { background: linear-gradient(135deg, #e74c3c, #c0392b); color: white; }
        .role-Finance { background: linear-gradient(135deg, #2ecc71, #27ae60); color: white; }
        .role-AI_ML { background: linear-gradient(135deg, #3498db, #2980b9); color: white; }
        .role-Executive { background: linear-gradient(135deg, #f39c12, #e67e22); color: white; }
        .role-Analytics { background: linear-gradient(135deg, #9b59b6, #8e44ad); color: white; }
        .role-Cybersecurity { background: linear-gradient(135deg, #1abc9c, #16a085); color: white; }

        /* ── Chat Messages ── */
        .chat-header {
            font-size: 24px;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 4px;
        }

        .chat-subheader {
            font-size: 14px;
            color: #8892b0;
            margin-bottom: 24px;
        }

        /* ── Status Indicators ── */
        .status-allowed {
            display: inline-block;
            padding: 3px 10px;
            background: rgba(46, 204, 113, 0.15);
            color: #2ecc71;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 500;
        }

        .status-blocked {
            display: inline-block;
            padding: 3px 10px;
            background: rgba(231, 76, 60, 0.15);
            color: #e74c3c;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 500;
        }

        /* ── Footer ── */
        .footer {
            text-align: center;
            padding: 20px;
            color: #8892b0;
            font-size: 12px;
            margin-top: 40px;
        }

        /* ── Metrics Cards ── */
        .metric-card {
            padding: 16px;
            background: rgba(255, 255, 255, 0.03);
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.06);
            text-align: center;
        }

        .metric-value {
            font-size: 24px;
            font-weight: 700;
            color: #64ffda;
        }

        .metric-label {
            font-size: 12px;
            color: #8892b0;
            margin-top: 4px;
        }
    </style>
    """, unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Session State Initialization
# ──────────────────────────────────────────────
def init_session_state():
    """Initialize all session state variables."""
    defaults = {
        "authenticated": False,
        "user": None,
        "chat_history": [],
        "index_built": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ──────────────────────────────────────────────
# FAISS Index Initialization
# ──────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def initialize_vectorstore():
    """Build or load the FAISS vector index.

    Cached so it only runs once per session.
    """
    if index_exists():
        vectorstore = load_index()
    else:
        with st.spinner("🔨 Building vector index for the first time... This may take a minute."):
            documents = load_all_documents()
            vectorstore = build_index(documents)

    # Set the vectorstore in the retrieval agent
    set_vectorstore(vectorstore)
    return vectorstore


# ──────────────────────────────────────────────
# Login Page
# ──────────────────────────────────────────────
def render_login_page():
    """Render the professional login page."""

    st.markdown("""
    <div class="login-container">
        <div class="login-logo">🛡️</div>
        <div class="login-title">DataNova AI Assistant</div>
        <div class="login-subtitle">Secure Enterprise Intelligence Platform</div>
    </div>
    """, unsafe_allow_html=True)

    # Center the login form
    col1, col2, col3 = st.columns([1, 1.2, 1])

    with col2:
        st.markdown("#### 🔐 Employee Login")

        employee_id = st.text_input(
            "Employee ID",
            placeholder="Enter your Employee ID (e.g., 13)",
            key="login_emp_id",
            label_visibility="collapsed",
        )

        login_clicked = st.button(
            "🚀 Login",
            use_container_width=True,
            type="primary",
        )

        if login_clicked:
            if not employee_id:
                st.error("⚠️ Please enter your Employee ID.")
                return

            try:
                user = authenticate_user(employee_id)
                st.session_state.authenticated = True
                st.session_state.user = user
                st.success(f"✅ Welcome, **{user['name']}**! Redirecting...")
                time.sleep(0.5)
                st.rerun()
            except ValueError as e:
                st.error(f"❌ {str(e)}")
            except Exception as e:
                st.error(f"❌ System error: {str(e)}")

        st.markdown("---")
        st.markdown(
            "<div style='text-align:center;color:#8892b0;font-size:12px;'>"
            "🔒 All sessions are monitored and logged for security."
            "</div>",
            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────
# Sidebar (After Login)
# ──────────────────────────────────────────────
def render_sidebar():
    """Render the sidebar with user profile and controls."""
    user = st.session_state.user

    with st.sidebar:
        # Profile Card
        role = user.get("role", "Unknown")
        role_class = f"role-{role}"

        st.markdown(f"""
        <div class="sidebar-profile">
            <div class="profile-name">👤 {user.get('name', 'User')}</div>
            <div class="profile-id">ID: {user.get('employee_id', 'N/A')} · {user.get('department', '')}</div>
            <span class="role-badge {role_class}">{role}</span>
        </div>
        """, unsafe_allow_html=True)

        # Access Level Info
        from tools.utils import get_allowed_departments
        allowed = get_allowed_departments(role)

        st.markdown("#### 📁 Your Data Access")
        for dept in allowed:
            icon = {"public": "🌐", "hr": "👥", "finance": "💰", "ai_ml": "🤖", "executive": "👔"}.get(dept, "📂")
            st.markdown(f"  {icon} `{dept}/`")

        st.markdown("---")

        # Quick Stats
        st.markdown("#### 📊 Session Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Queries", len(st.session_state.chat_history) // 2)
        with col2:
            blocked = sum(
                1 for msg in st.session_state.chat_history
                if msg.get("role") == "assistant" and "blocked" in msg.get("status", "")
            )
            st.metric("Blocked", blocked)

        st.markdown("---")

        # Logout
        if st.button("🚪 Logout", use_container_width=True, type="secondary"):
            st.session_state.authenticated = False
            st.session_state.user = None
            st.session_state.chat_history = []
            st.rerun()

        # Footer
        st.markdown(
            "<div class='footer'>Secure Agentic AI v1.0<br>"
            "Powered by LangGraph + Groq</div>",
            unsafe_allow_html=True,
        )


# ──────────────────────────────────────────────
# Chat Interface
# ──────────────────────────────────────────────
def render_chat_interface():
    """Render the main chat interface."""
    user = st.session_state.user

    # Header
    st.markdown(
        f'<div class="chat-header">🛡️ DataNova AI Assistant</div>'
        f'<div class="chat-subheader">Secure enterprise intelligence · Logged in as {user["name"]} ({user["role"]})</div>',
        unsafe_allow_html=True,
    )

    # Display chat history
    for message in st.session_state.chat_history:
        role = message.get("role", "user")
        content = message.get("content", "")

        with st.chat_message(role, avatar="🧑‍💼" if role == "user" else "🛡️"):
            st.markdown(content)

            # Show status badge for assistant messages
            if role == "assistant" and "status" in message:
                status = message["status"]
                if status == "blocked":
                    st.markdown(
                        '<span class="status-blocked">🚫 BLOCKED</span>',
                        unsafe_allow_html=True,
                    )
                else:
                    stats = message.get("stats", {})
                    docs_info = f"📄 {stats.get('docs_filtered', 0)} docs"
                    latency_info = f"⚡ {stats.get('latency_ms', 0):.0f}ms"
                    st.markdown(
                        f'<span class="status-allowed">✅ {docs_info} · {latency_info}</span>',
                        unsafe_allow_html=True,
                    )

    # User input
    user_query = st.chat_input("Ask a question about your authorized data...")

    if user_query:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query,
        })

        # Display user message
        with st.chat_message("user", avatar="🧑‍💼"):
            st.markdown(user_query)

        # Process with the agent pipeline
        with st.chat_message("assistant", avatar="🛡️"):
            with st.spinner("🔄 Processing through secure pipeline..."):
                with LatencyTimer() as timer:
                    result = run_pipeline(
                        user=user,
                        query=user_query,
                    )

                # Update latency in the result
                latency_ms = timer.elapsed_ms
                final_answer = result.get("final_answer", "No response generated.")
                guardrail_status = result.get("guardrail_status", "allowed")

                # Display the response
                st.markdown(final_answer)

                # Show status
                if guardrail_status == "blocked":
                    st.markdown(
                        '<span class="status-blocked">🚫 BLOCKED</span>',
                        unsafe_allow_html=True,
                    )
                else:
                    docs_filtered = len(result.get("filtered_docs", []))
                    st.markdown(
                        f'<span class="status-allowed">✅ 📄 {docs_filtered} docs · ⚡ {latency_ms:.0f}ms</span>',
                        unsafe_allow_html=True,
                    )

        # Add assistant message to history
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": final_answer,
            "status": guardrail_status,
            "stats": {
                "docs_retrieved": len(result.get("retrieved_docs", [])),
                "docs_filtered": len(result.get("filtered_docs", [])),
                "latency_ms": latency_ms,
            },
        })


# ──────────────────────────────────────────────
# Main Application
# ──────────────────────────────────────────────
def main():
    """Main application entry point."""
    load_custom_css()
    init_session_state()

    if not st.session_state.authenticated:
        render_login_page()
    else:
        # Initialize vectorstore (cached)
        initialize_vectorstore()

        # Render UI
        render_sidebar()
        render_chat_interface()


if __name__ == "__main__":
    main()
