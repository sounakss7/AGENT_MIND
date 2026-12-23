import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from io import BytesIO
try:
    from PyPDF2 import PdfReader
except ImportError:
    PdfReader = None
try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None
try:
    import pytesseract
except ImportError:
    pytesseract = None
from datetime import datetime, timezone
import re
import time
import hashlib
import pandas as pd
import random
from urllib.parse import quote_plus
import asyncio
import json
import html
from collections import defaultdict

# --- TTS Library ---
try:
    from gtts import gTTS
except ImportError:
    gTTS = None

# --- LangChain Schema for Memory ---
try:
    from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
except ImportError:
    from langchain.schema import HumanMessage, AIMessage
    BaseMessage = object

# --- Import the Agent Logic ---
from agent import (
    build_agent,
    file_analysis_tool,
    extract_file_text,
    swap_comparison_response,
    promote_candidate_as_winner,
    MODEL_BENCHMARKS,
    SelfRouter,
    self_route_query,
)

# --- Vector Memory ---
from vector_memory import (
    save_memory,
    clear_memory,
    get_memory_count,
    get_all_memories,
    retrieve_relevant_memory,
)

# --- Security Layer ---
from security_guard import (
    input_guard,
    output_guard,
    memory_guard,
    audit_logger,
    make_session_id,
    generate_ephemeral_id,
    mask_session_id,
    guarded_stream,
    wrap_untrusted_data,
    get_secret,
)
from backend.config import get_settings
from backend.database import ChatDatabase
from backend.auth import (
    authenticate_account,
    create_demo_guest_session,
    register_account,
    resend_signup_otp,
    send_email_otp,
    verify_email_otp,
)
from backend.otp_mailer import describe_mailer_mode, is_resend_sandbox_only, mailer_configured

# =================================================================================
# PAGE SETUP
# =================================================================================
st.set_page_config(page_title="🤖 Neuroplexa AI", page_icon="🧠", layout="wide")


@st.cache_resource
def _get_cached_db(database_url: str) -> ChatDatabase:
    db = ChatDatabase(database_url)
    db.init_schema()
    return db


def get_auth_infra():
    settings = get_settings()
    # Read fresh values from st.secrets / env on each run so Secrets updates apply without stale cache.
    settings.supabase_url = get_secret("SUPABASE_URL") or settings.supabase_url
    settings.supabase_anon_key = (
        get_secret("SUPABASE_ANON_KEY")
        or get_secret("SUPABASE_PUBLISHABLE_KEY")
        or settings.supabase_anon_key
    )
    settings.supabase_jwt_secret = get_secret("SUPABASE_JWT_SECRET") or settings.supabase_jwt_secret
    settings.supabase_secret_key = get_secret("SUPABASE_SECRET_KEY") or settings.supabase_secret_key
    settings.smtp_host = get_secret("SMTP_HOST") or settings.smtp_host
    smtp_port_s = get_secret("SMTP_PORT").strip()
    if smtp_port_s:
        try:
            settings.smtp_port = int(smtp_port_s)
        except ValueError:
            pass
    settings.smtp_user = get_secret("SMTP_USER") or settings.smtp_user
    settings.smtp_pass = get_secret("SMTP_PASS") or settings.smtp_pass
    settings.smtp_from = get_secret("SMTP_FROM") or settings.smtp_from
    settings.resend_api_key = get_secret("RESEND_API_KEY") or settings.resend_api_key
    db_secret = get_secret("DATABASE_URL")
    if db_secret:
        settings.database_url = db_secret
    pepper_secret = get_secret("AUTH_PEPPER")
    if pepper_secret:
        settings.auth_pepper = pepper_secret
    jwt_secret = get_secret("JWT_SECRET_KEY")
    if jwt_secret:
        settings.jwt_secret_key = jwt_secret
    db = _get_cached_db(settings.database_url)
    return settings, db


def is_admin() -> bool:
    """Check if the current environment has administrative privileges enabled."""
    try:
        return bool(st.secrets.get("ADMIN", False))
    except Exception:
        return False

# =================================================================================
# SESSION ID & AUTH STATE — PRIVATE EPHEMERAL DEFAULT UNTIL SIGNED IN
# =================================================================================
if "session_id" not in st.session_state:
    st.session_state.session_id = generate_ephemeral_id()

if "manual_name_set" not in st.session_state:
    st.session_state.manual_name_set = False

if "authenticated_user" not in st.session_state:
    st.session_state.authenticated_user = None

if "auth_token" not in st.session_state:
    st.session_state.auth_token = ""

if "auth_attempts" not in st.session_state:
    st.session_state.auth_attempts = 0

if "auth_lockout_until" not in st.session_state:
    st.session_state.auth_lockout_until = 0.0

SESSION_ID = st.session_state.session_id


# =================================================================================
# HELPER FUNCTIONS
# =================================================================================

def generate_audio_from_text(text: str) -> bytes | None:
    text = re.sub(r'(\*\*|##|###|####|`|```)', '', text)
    if not text or not text.strip():
        return None
    try:
        audio_fp = BytesIO()
        tts = gTTS(text=text, lang='en')
        tts.write_to_fp(audio_fp)
        audio_fp.seek(0)
        return audio_fp.getvalue()
    except Exception as e:
        print(f"Error generating TTS audio: {e}")
        return None


def create_copy_button(text_to_copy: str, button_key: str):
    button_id = f"copy_btn_{button_key}"
    # Embed text safely via json.dumps and escape </script> to prevent script termination / XSS
    safe_json = json.dumps(text_to_copy).replace("</script>", "<\\/script>").replace("</Script>", "<\\/Script>")
    html_code = f"""
        <html><body style="margin:0;padding:0;background:transparent;overflow:hidden;display:flex;align-items:center;height:40px;">
        <button id="{button_id}" style="
            height: 38px; padding: 0 16px; border-radius: 10px; cursor: pointer;
            background: rgba(17, 24, 39, 0.9); border: 1px solid rgba(148, 163, 184, 0.28);
            color: #e2e8f0; font-size: 13.5px; font-weight: 500;
            font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
            display: inline-flex; align-items: center; gap: 6px;
            transition: all 0.15s ease;">
            📋 Copy Response
        </button>
        <script>
            (function() {{
                const copyText = {safe_json};
                const btn = document.getElementById("{button_id}");
                if (btn) {{
                    btn.addEventListener("mouseenter", function() {{
                        if (!btn.dataset.copied) btn.style.borderColor = "rgba(99, 102, 241, 0.75)";
                    }});
                    btn.addEventListener("mouseleave", function() {{
                        if (!btn.dataset.copied) btn.style.borderColor = "rgba(148, 163, 184, 0.28)";
                    }});
                    btn.addEventListener("click", function() {{
                        navigator.clipboard.writeText(copyText).then(function() {{
                            const originalText = btn.innerHTML;
                            btn.dataset.copied = "1";
                            btn.innerHTML = '✓ Copied';
                            btn.style.borderColor = "#10b981";
                            btn.style.background = "rgba(16, 185, 129, 0.18)";
                            btn.style.color = "#6ee7b7";
                            setTimeout(function() {{
                                delete btn.dataset.copied;
                                btn.innerHTML = originalText;
                                btn.style.borderColor = "rgba(148, 163, 184, 0.28)";
                                btn.style.background = "rgba(17, 24, 39, 0.9)";
                                btn.style.color = "#e2e8f0";
                            }}, 2000);
                        }}, function(err) {{
                            console.error('Could not copy text: ', err);
                        }});
                    }});
                }}
            }})();
        </script></body></html>"""
    try:
        import streamlit.components.v1 as components
        components.html(html_code, height=40)
    except Exception:
        pass


def set_animated_fluid_background():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        code, pre {
            font-family: 'JetBrains Mono', monospace !important;
        }
        .stApp {
            background-color: #0b0f19;
            background-image:
                radial-gradient(circle at 15% 10%, rgba(99, 102, 241, 0.14), transparent 40%),
                radial-gradient(circle at 86% 85%, rgba(16, 185, 129, 0.08), transparent 42%);
            color: #f3f4f6;
        }
        /* Comfortable centered workspace width & clean top breathing room */
        [data-testid="stMainBlockContainer"], .block-container {
            max-width: 1080px !important;
            padding-top: 2.1rem !important;
            padding-bottom: 3rem !important;
            padding-left: 1.75rem !important;
            padding-right: 1.75rem !important;
        }
        /* Hide default Streamlit deploy button & footer chrome */
        #MainMenu, footer, [data-testid="stAppDeployButton"] {
            visibility: hidden;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        /* Custom dark scrollbars */
        ::-webkit-scrollbar {
            width: 7px;
            height: 7px;
        }
        ::-webkit-scrollbar-track {
            background: rgba(15, 23, 42, 0.4);
        }
        ::-webkit-scrollbar-thumb {
            background: rgba(148, 163, 184, 0.28);
            border-radius: 999px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(99, 102, 241, 0.55);
        }
        /* Sidebar surface */
        [data-testid="stSidebar"] > div:first-child {
            background: linear-gradient(180deg, #0e1424 0%, #0b0f19 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.07);
        }
        /* Segmented Tabs Polish */
        [data-baseweb="tab-list"] {
            gap: 6px !important;
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(255, 255, 255, 0.07);
            border-radius: 12px;
            padding: 4px 6px;
            width: fit-content;
            margin-bottom: 10px;
        }
        [data-baseweb="tab"] {
            border-radius: 8px !important;
            padding: 6px 14px !important;
            font-size: 0.86rem !important;
            font-weight: 500 !important;
            color: #94a3b8 !important;
            border-bottom: none !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background: rgba(99, 102, 241, 0.22) !important;
            color: #e0e7ff !important;
        }
        [data-baseweb="tab-highlight"] {
            display: none !important;
        }
        /* Sleek rounded chat bubbles */
        [data-testid="stChatMessage"], [data-testid="chat-message-container"] {
            background: rgba(17, 24, 39, 0.78);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 16px;
            padding: 18px 20px !important;
            margin-bottom: 14px;
        }
        /* Crisp code blocks without horizontal clipping */
        [data-testid="stCode"], pre {
            background: #090e1a !important;
            border: 1px solid rgba(148, 163, 184, 0.16) !important;
            border-radius: 10px !important;
            overflow-x: auto !important;
            max-width: 100% !important;
        }
        /* Buttons & Forms */
        .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
            border-radius: 10px !important;
            font-weight: 500 !important;
            min-height: 38px !important;
            transition: transform 0.12s ease, border-color 0.15s ease !important;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover {
            border-color: rgba(99, 102, 241, 0.75) !important;
        }
        /* Top Workspace Bar */
        .np-topbar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            background: rgba(17, 24, 39, 0.72);
            border: 1px solid rgba(99, 102, 241, 0.22);
            border-radius: 14px;
            padding: 12px 18px;
            margin: 4px 0 14px 0;
        }
        .np-brand-title {
            font-size: 2.0rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            background: linear-gradient(90deg, #ffffff 0%, #a5b4fc 60%, #6ee7b7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 4px;
        }
        .np-topbar-title {
            font-size: 1.25rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #ffffff 0%, #a5b4fc 65%, #6ee7b7 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        .np-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin: 10px 0 18px 0;
        }
        .np-pill {
            font-size: 0.76rem;
            font-weight: 500;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(99, 102, 241, 0.12);
            border: 1px solid rgba(99, 102, 241, 0.28);
            color: #c7d2fe;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .np-account-card {
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(99, 102, 241, 0.25);
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 10px;
            overflow: hidden;
        }
        .np-arena-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            padding-bottom: 10px;
            margin-bottom: 10px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        }
        .np-arena-group {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
        }
        .np-badge-win {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(16, 185, 129, 0.15);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #6ee7b7;
            white-space: nowrap;
        }
        .np-badge-alt {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.78rem;
            font-weight: 500;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(148, 163, 184, 0.14);
            border: 1px solid rgba(148, 163, 184, 0.32);
            color: #cbd5e1;
            white-space: nowrap;
        }
        .np-badge-judge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 0.76rem;
            font-weight: 500;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(99, 102, 241, 0.14);
            border: 1px solid rgba(99, 102, 241, 0.35);
            color: #c7d2fe;
            white-space: nowrap;
        }
        .np-model-code {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: #94a3b8;
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(148, 163, 184, 0.22);
            padding: 2px 7px;
            border-radius: 6px;
            white-space: nowrap;
        }
        .np-judge-banner {
            background: rgba(99, 102, 241, 0.08);
            border: 1px solid rgba(99, 102, 241, 0.24);
            border-radius: 12px;
            padding: 14px 16px;
            margin: 6px 0 8px 0;
        }
        .history-card {
            background: rgba(17, 24, 39, 0.75);
            border: 1px solid rgba(99, 102, 241, 0.25);
            border-radius: 12px;
            padding: 12px 16px;
            margin-bottom: 8px;
        }
        .date-header {
            color: #a5b4fc;
            font-size: 1.05rem;
            font-weight: 600;
            margin: 16px 0 8px 0;
            border-bottom: 1px solid rgba(99, 102, 241, 0.25);
            padding-bottom: 4px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

set_animated_fluid_background()


# =================================================================================
# LOAD SECRETS (Graceful fallback for optional keys)
# =================================================================================
google_api_key     = get_secret("GOOGLE_API_KEY")
pollinations_token = get_secret("POLLINATIONS_TOKEN")
groq_api_key       = get_secret("GROQ_API_KEY")
mistral_api_key    = get_secret("MISTRAL_API_KEY")
tavily_api_key     = get_secret("TAVILY_API_KEY")
deepseek_api_key   = get_secret("DEEPSEEK_API_KEY")
kimi_api_key       = get_secret("KIMI_API_KEY")

if not google_api_key and not groq_api_key and not deepseek_api_key:
    st.warning("⚠️ No primary LLM API key (Gemini, Groq, or DeepSeek) is configured. Please provide your keys in .streamlit/secrets.toml or environment variables.")



# =================================================================================
# SESSION STATE
# =================================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "trajectory" not in st.session_state:
    st.session_state.trajectory = []
if "metrics" not in st.session_state:
    st.session_state.metrics = {
        "total_requests":  0,
        "tool_usage":      {"Comparison": 0, "Image Gen": 0, "Web Search": 0, "File Analysis": 0},
        "total_latency":   0.0,
        "average_latency": 0.0,
        "accuracy_feedback": {"👍": 0, "👎": 0},
        "human_overrides": 0,
        "last_query_details": {},
    }
if "security_events" not in st.session_state:
    st.session_state.security_events = []   # in-session event log for sidebar badge
if "file_cache" not in st.session_state:
    st.session_state.file_cache = {}


# =================================================================================
# HISTORY BROWSER HELPERS
# =================================================================================

def label_date(ts_str: str) -> str:
    try:
        dt    = datetime.fromisoformat(ts_str)
        today = datetime.utcnow().date()
        diff  = (today - dt.date()).days
        if diff == 0:   return "📅 Today"
        elif diff == 1: return "📅 Yesterday"
        elif diff < 7:  return f"📅 {dt.strftime('%A')}"
        else:           return f"📅 {dt.strftime('%B %d, %Y')}"
    except Exception:
        return "📅 Unknown Date"


def format_time(ts_str: str) -> str:
    try:
        return datetime.fromisoformat(ts_str).strftime("%I:%M %p")
    except Exception:
        return ""


def group_messages_into_conversations(messages: list) -> list:
    turns = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg.get("role") == "user":
            asst_msg = messages[i + 1] if (i + 1 < len(messages) and
                       messages[i + 1].get("role") == "assistant") else None
            turns.append({
                "date_label":   label_date(msg.get("timestamp", "")),
                "time":         format_time(msg.get("timestamp", "")),
                "timestamp":    msg.get("timestamp", ""),
                "user_content": msg.get("content", ""),
                "asst_content": asst_msg.get("content", "") if asst_msg else "",
            })
            i += 2 if asst_msg else 1
        else:
            i += 1

    grouped = defaultdict(list)
    for turn in turns:
        grouped[turn["date_label"]].append(turn)

    date_order    = ["📅 Today", "📅 Yesterday"]
    sorted_groups = []
    for label in date_order:
        if label in grouped:
            sorted_groups.append((label, grouped[label]))
    for label, turns in grouped.items():
        if label not in date_order:
            sorted_groups.append((label, turns))
    return sorted_groups


def detect_tool(content: str) -> tuple[str, str]:
    if "🏆 Judged Best Answer" in content:
        return "⚖️ Comparison", "#4f8ef7"
    elif "Image generated" in content or "Your prompt:" in content:
        return "🎨 Image Gen", "#8e44ad"
    elif "web search" in content.lower() or "search results" in content.lower():
        return "🌐 Web Search", "#1abc9c"
    elif "file" in content.lower() or "document" in content.lower():
        return "📂 File Analysis", "#e67e22"
    else:
        return "⚖️ Comparison", "#4f8ef7"


def render_history_tab():
    SESSION_ID = st.session_state.session_id
    st.markdown("## 📜 Chat History Browser")
    st.caption(f"Showing all past conversations for memory ID: `{mask_session_id(SESSION_ID)}`")

    col_r, col_s, _ = st.columns([1, 1, 6])
    with col_r:
        if st.button("🔄 Refresh", use_container_width=True):
            if "history_cache" in st.session_state:
                del st.session_state["history_cache"]
            st.rerun()
    with col_s:
        search_term = st.text_input(
            "🔍 Search memories...", placeholder="e.g. Python, cricket",
            label_visibility="collapsed", key="history_search",
        )
    st.markdown("---")

    if "history_cache" not in st.session_state:
        with st.spinner("Loading your conversation history from Qdrant..."):
            st.session_state.history_cache = get_all_memories(SESSION_ID)

    all_messages = st.session_state.history_cache
    if search_term:
        all_messages = [m for m in all_messages
                        if search_term.lower() in m.get("content", "").lower()]

    if not all_messages:
        st.info("🧠 No memories found yet. Start chatting and your conversations will appear here!")
        return

    grouped     = group_messages_into_conversations(all_messages)
    total_turns = sum(len(t) for _, t in grouped)

    m1, m2, m3 = st.columns(3)
    m1.metric("💬 Total Conversations", total_turns)
    m2.metric("🧠 Total Messages", len(all_messages))
    m3.metric("📅 Days Active", len(grouped))
    st.markdown("---")

    for date_label, turns in grouped:
        st.markdown(
            f"<div class='date-header'>{date_label} — "
            f"{len(turns)} conversation{'s' if len(turns) > 1 else ''}</div>",
            unsafe_allow_html=True,
        )
        for idx, turn in enumerate(reversed(turns)):
            user_preview   = (turn["user_content"][:80] + "…"
                              if len(turn["user_content"]) > 80
                              else turn["user_content"])
            tool_label, tool_color = detect_tool(turn["asst_content"])
            expander_title = f"{turn['time']}  |  {tool_label}  |  \"{user_preview}\""

            with st.expander(expander_title, expanded=False):
                badge_col, ts_col = st.columns([1, 3])
                with badge_col:
                    st.markdown(
                        f'<span style="background:{tool_color};color:white;padding:3px 10px;'
                        f'border-radius:12px;font-size:0.8rem;font-weight:bold">{tool_label}</span>',
                        unsafe_allow_html=True,
                    )
                with ts_col:
                    st.caption(f"🕐 {turn['timestamp'][:19].replace('T', ' ')} UTC")
                st.markdown("---")

                user_escaped = html.escape(turn["user_content"])
                st.markdown(
                    f'<div style="background:rgba(79,142,247,0.15);border-left:3px solid #4f8ef7;'
                    f'padding:10px 14px;border-radius:6px;margin-bottom:8px">'
                    f'{user_escaped}</div>',
                    unsafe_allow_html=True,
                )

                if turn["asst_content"]:
                    st.markdown("**🤖 Neuroplexa replied:**")
                    asst_text = turn["asst_content"]
                    asst_escaped = html.escape(asst_text[:1500])
                    if len(asst_text) > 1500:
                        st.markdown(
                            f'<div style="background:rgba(26,188,156,0.1);border-left:3px solid #1abc9c;'
                            f'padding:10px 14px;border-radius:6px">{asst_escaped}…</div>',
                            unsafe_allow_html=True,
                        )
                        with st.expander("Show full response"):
                            st.markdown(asst_text)
                    else:
                        asst_full_escaped = html.escape(asst_text)
                        st.markdown(
                            f'<div style="background:rgba(26,188,156,0.1);border-left:3px solid #1abc9c;'
                            f'padding:10px 14px;border-radius:6px">{asst_full_escaped}</div>',
                            unsafe_allow_html=True,
                        )

                st.markdown("")
                if st.button("↩️ Reload this conversation into chat",
                             key=f"reload_{date_label}_{idx}", use_container_width=False):
                    st.session_state.messages = [
                        {"role": "user",      "text": turn["user_content"]},
                        {"role": "assistant", "text": turn["asst_content"], "audio_bytes": None},
                    ]
                    st.success("✅ Loaded! Switch to the 💬 Chat tab to continue.")


# =================================================================================
# SECURITY DASHBOARD
# =================================================================================

def render_security_tab():
    st.markdown("## 🔒 Security Dashboard")
    st.caption("Real-time audit log of all security events for your session.")

    SESSION_ID = st.session_state.session_id
    admin_mode = is_admin()

    col_r, _ = st.columns([1, 7])
    with col_r:
        if st.button("🔄 Refresh Events", use_container_width=True):
            for k in ["audit_cache", "audit_cache_my", "audit_cache_all"]:
                if k in st.session_state:
                    del st.session_state[k]
            st.rerun()

    # Scope selection: only administrators can view all sessions
    if admin_mode:
        col_s1, _ = st.columns([2, 5])
        with col_s1:
            scope = st.radio(
                "Scope (Admin):", ["My session only", "All sessions"],
                horizontal=True, key="audit_scope",
            )
    else:
        scope = "My session only"

    # Load audit events based on permission and scope
    if scope == "All sessions" and admin_mode:
        if "audit_cache_all" not in st.session_state:
            with st.spinner("Loading all security events from Qdrant..."):
                st.session_state.audit_cache_all = audit_logger.get_events(limit=500)
        events_pool = st.session_state.audit_cache_all
        stats = audit_logger.get_stats()
    else:
        if "audit_cache_my" not in st.session_state:
            with st.spinner("Loading your session events from Qdrant..."):
                st.session_state.audit_cache_my = audit_logger.get_events(session_id=SESSION_ID, limit=500)
        events_pool = st.session_state.audit_cache_my
        stats = audit_logger.get_stats(session_id=SESSION_ID)

    # Summary metrics (strictly scoped)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🔍 Total Events",       stats["total"])
    c2.metric("✅ INFO",               stats["by_severity"].get("INFO",  0))
    c3.metric("⚠️ WARN",              stats["by_severity"].get("WARN",  0), delta_color="inverse")
    c4.metric("🚫 BLOCKED",           stats["by_severity"].get("BLOCK", 0), delta_color="inverse")
    c5.metric("💉 Injections Today",  stats.get("injections_today", 0),    delta_color="inverse")

    st.markdown("---")

    # Event type bar chart
    if stats["by_type"]:
        st.markdown("#### 📊 Event Breakdown")
        type_df = pd.DataFrame(
            list(stats["by_type"].items()), columns=["Event Type", "Count"]
        ).sort_values("Count", ascending=False)
        st.bar_chart(type_df.set_index("Event Type"), height=200)

    st.markdown("---")

    # Filter controls
    sev_filter = st.multiselect(
        "Filter by severity:", ["INFO", "WARN", "BLOCK"],
        default=["WARN", "BLOCK"], key="audit_sev",
    )

    events_to_show = events_pool
    if sev_filter:
        events_to_show = [e for e in events_to_show if e.get("severity") in sev_filter]

    st.markdown(f"**Showing {len(events_to_show)} event(s)**")
    st.markdown("---")

    if not events_to_show:
        st.success("✅ No security events matching your filter. All clear!")
        return

    SEVERITY_ICONS = {"INFO": "🟢", "WARN": "🟡", "BLOCK": "🔴"}

    for evt in events_to_show[:100]:
        sev     = evt.get("severity",   "INFO")
        etype   = evt.get("event_type", "UNKNOWN")
        ts      = evt.get("timestamp",  "")[:19].replace("T", " ")
        raw_sid = evt.get("session_id", "")
        sid     = mask_session_id(raw_sid)
        icon    = SEVERITY_ICONS.get(sev, "⚪")
        detail  = evt.get("detail",   "")
        finds   = evt.get("findings", [])

        with st.expander(f"{icon} `{etype}`  |  {ts}  |  session: `{sid}`", expanded=False):
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**Severity:** `{sev}`")
                st.markdown(f"**Event:** `{etype}`")
            with col_b:
                st.markdown(f"**Time:** {ts} UTC")
                st.markdown(f"**Session:** `{sid}`")
            if detail:
                st.markdown(f"**Detail:** {detail}")
            if finds:
                st.markdown(f"**Findings:** `{', '.join(str(f) for f in finds)}`")


def _clear_pending_otp() -> None:
    for key in ["pending_otp_email", "pending_otp_mode", "pending_otp_notice"]:
        st.session_state.pop(key, None)


def _activate_auth_session(auth_res: dict) -> None:
    u = auth_res["user"]
    st.session_state.authenticated_user = {
        "user_id": u.user_id,
        "email": u.email,
        "name": u.name,
        "provider": u.provider,
        "memory_session_id": u.memory_session_id,
    }
    st.session_state.auth_token = auth_res["access_token"]
    st.session_state.auth_attempts = 0
    st.session_state.display_name = u.name
    st.session_state.session_id = u.memory_session_id
    st.session_state.manual_name_set = True
    _clear_pending_otp()
    for cache_key in ["history_cache", "audit_cache", "audit_cache_my", "audit_cache_all"]:
        if cache_key in st.session_state:
            del st.session_state[cache_key]
    audit_logger.log(u.memory_session_id, "AUTH_SUCCESS", detail=f"User signed in via {u.provider} auth.")


def _record_auth_failure(identifier: str, reason: str) -> None:
    st.session_state.auth_attempts += 1
    masked = mask_session_id(identifier or "anonymous")
    if st.session_state.auth_attempts >= 5:
        st.session_state.auth_lockout_until = time.time() + 60.0
        audit_logger.log(masked, "AUTH_LOCKOUT", detail="Maximum 5 failed auth attempts reached. Locked out for 60s.")
        st.error("⛔ Maximum 5 failed attempts reached. Locked out for 60 seconds.")
    else:
        left = 5 - st.session_state.auth_attempts
        audit_logger.log(masked, "AUTH_FAILED", detail=f"{reason} ({left} attempts remaining).")
        st.error(f"{reason} ({left} attempts remaining)")


def render_auth_gate() -> None:
    settings, db = get_auth_infra()
    using_supabase = bool(settings.supabase_url and settings.supabase_anon_key)
    using_mailer = mailer_configured(settings)
    mailer_label = describe_mailer_mode(settings) or "Custom SMTP OTP"
    sandbox_resend_only = is_resend_sandbox_only(settings)
    otp_ready = using_supabase or using_mailer
    if using_supabase and using_mailer:
        mode_label = f"Supabase Auth + {mailer_label}"
    elif using_mailer:
        mode_label = f"{mailer_label} + Local DB"
    elif using_supabase:
        mode_label = "Supabase Auth (Email OTP)"
    else:
        mode_label = "Local JWT + PBKDF2-SHA256"

    with st.sidebar:
        st.markdown('<div class="np-brand-title" style="font-size:1.5rem;">🧠 Neuroplexa AI</div>', unsafe_allow_html=True)
        st.caption("Multi-Model Agentic Workspace")
        st.info("Sign in or use 1-Click Demo Guest on the right to start chatting.")
        st.caption(f"Auth Mode: `{mode_label}`")

    _, center_col, _ = st.columns([0.65, 1.7, 0.65])
    with center_col:
        st.markdown(
            """
            <div class="np-brand-title">🧠 Neuroplexa AI Workspace</div>
            <div style="color:#9ca3af; font-size:0.95rem; margin-bottom:8px;">
                Multi-model reasoning arena with identity-scoped vector memory &amp; guardrails.
            </div>
            <div class="np-pill-row">
                <span class="np-pill">⚡ SelfRouter (&lt;0.1ms)</span>
                <span class="np-pill">⚔️ Blind MoA Judge</span>
                <span class="np-pill">🔐 HMAC-Scoped Memory</span>
                <span class="np-pill">🛡️ 4-Layer Guardrails</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        now = time.time()
        lockout_time = st.session_state.get("auth_lockout_until", 0.0)
        is_locked = isinstance(lockout_time, (int, float)) and (now < lockout_time)
        if is_locked:
            st.error(f"⛔ Authentication temporarily locked. Retry in {int(lockout_time - now)}s.")

        pending_email = st.session_state.get("pending_otp_email", "")
        pending_mode = st.session_state.get("pending_otp_mode", "signup")
        pending_notice = st.session_state.get("pending_otp_notice", "")

        with st.container(border=True):
            if pending_email and otp_ready:
                st.markdown("#### 📩 Verify Your Email Code")
                if pending_notice:
                    st.success(pending_notice)
                st.info(f"Enter the verification code sent to **{pending_email}**.")

                with st.form("verify_otp_form", clear_on_submit=False, border=False):
                    otp_code = st.text_input("Verification Code (OTP)", placeholder="e.g. 123456", max_chars=16)
                    otp_submit = st.form_submit_button(
                        "✅ Verify Code & Sign In",
                        use_container_width=True,
                        disabled=is_locked,
                        type="primary",
                    )
                if otp_submit:
                    try:
                        res = verify_email_otp(pending_email, otp_code, settings, db, otp_type=pending_mode)
                        _activate_auth_session(res)
                        st.rerun()
                    except ValueError as err:
                        _record_auth_failure(pending_email, str(err))
                    except Exception as exc:
                        st.error(f"Verification service error: {exc}")

                c_resend, c_back = st.columns(2)
                with c_resend:
                    if st.button("🔄 Resend Code", use_container_width=True, disabled=is_locked):
                        last_ts = float(st.session_state.get("otp_last_sent_ts", 0.0))
                        wait_s = int(60 - (time.time() - last_ts))
                        if wait_s > 0:
                            st.warning(f"Please wait {wait_s}s before requesting another code.")
                        else:
                            try:
                                if pending_mode == "signup":
                                    resend_signup_otp(pending_email, settings, db=db)
                                else:
                                    send_email_otp(pending_email, settings, create_user=True, db=db)
                                st.session_state.otp_last_sent_ts = time.time()
                                st.session_state.pending_otp_notice = f"Fresh code sent to {pending_email}!"
                                st.rerun()
                            except ValueError as err:
                                st.error(str(err))
                            except Exception as exc:
                                st.error(f"Resend error: {exc}")
                with c_back:
                    if st.button("⬅️ Change Email", use_container_width=True):
                        _clear_pending_otp()
                        st.rerun()
            else:
                signin_tab, signup_tab, otp_tab = st.tabs(["🔐 Sign In", "📝 Create Account", "🔢 Email OTP"])

                with signin_tab:
                    with st.form("signin_form", clear_on_submit=False, border=False):
                        si_email = st.text_input("Email Address", placeholder="sounak@example.com")
                        si_pass = st.text_input("Password", type="password", placeholder="Enter your password")
                        si_submit = st.form_submit_button("Sign In", use_container_width=True, disabled=is_locked, type="primary")
                    if si_submit:
                        try:
                            res = authenticate_account(si_email, si_pass, settings, db)
                            _activate_auth_session(res)
                            st.rerun()
                        except ValueError as err:
                            err_msg = str(err)
                            if using_supabase and ("not confirmed" in err_msg.lower() or "confirm your email" in err_msg.lower()):
                                st.session_state.pending_otp_email = si_email.strip().lower()
                                st.session_state.pending_otp_mode = "signup"
                                st.session_state.pending_otp_notice = "Your email isn't verified yet. Enter your OTP or click Resend Code."
                                st.rerun()
                            _record_auth_failure(si_email, err_msg)
                        except Exception as exc:
                            st.error(f"Authentication service error: {exc}")

                with signup_tab:
                    with st.form("signup_form", clear_on_submit=False, border=False):
                        su_name = st.text_input("Full Name", placeholder="Sounak Sarkar")
                        su_email = st.text_input("Email Address", placeholder="sounak@example.com")
                        c_pw1, c_pw2 = st.columns(2)
                        with c_pw1:
                            su_pass = st.text_input("Password (8+ chars)", type="password")
                        with c_pw2:
                            su_confirm = st.text_input("Confirm Password", type="password")
                        su_submit = st.form_submit_button("Create Account", use_container_width=True, disabled=is_locked, type="primary")
                    if su_submit:
                        if su_pass != su_confirm:
                            st.error("Passwords do not match.")
                        else:
                            try:
                                res = register_account(su_email, su_name, su_pass, settings, db)
                                if res.get("requires_email_confirmation"):
                                    st.session_state.pending_otp_email = su_email.strip().lower()
                                    st.session_state.pending_otp_mode = "signup"
                                    st.session_state.otp_last_sent_ts = time.time()
                                    st.session_state.pending_otp_notice = "Account created! Check your inbox for the verification code."
                                    st.rerun()
                                else:
                                    _activate_auth_session(res)
                                    st.rerun()
                            except ValueError as err:
                                st.error(str(err))
                            except Exception as exc:
                                st.error(f"Registration error: {exc}")

                with otp_tab:
                    if not otp_ready:
                        st.info("Passwordless Email OTP activates when Custom SMTP/Resend or Supabase Auth is configured.")
                    else:
                        with st.form("send_otp_form", clear_on_submit=False, border=False):
                            otp_email = st.text_input("Email Address", placeholder="sounak@example.com", key="otp_login_email")
                            otp_req_btn = st.form_submit_button(
                                "📩 Send 6-Digit Login Code",
                                use_container_width=True,
                                disabled=is_locked,
                                type="primary",
                            )
                        if otp_req_btn:
                            try:
                                send_email_otp(otp_email, settings, create_user=True, db=db)
                                st.session_state.pending_otp_email = otp_email.strip().lower()
                                st.session_state.pending_otp_mode = "email"
                                st.session_state.otp_last_sent_ts = time.time()
                                st.session_state.pending_otp_notice = "6-digit code sent! Check your inbox."
                                st.rerun()
                            except ValueError as err:
                                st.error(str(err))
                            except Exception as exc:
                                st.error(f"OTP service error: {exc}")
                        if sandbox_resend_only:
                            st.caption(
                                "ℹ️ Resend sandbox (`onboarding@resend.dev`) only emails the Resend account owner. "
                                "Configure `SMTP_USER` + `SMTP_PASS` (Gmail App Password) or a verified `SMTP_FROM` domain for external emails, or use Demo Guest below."
                            )

        if st.button("🚀 Continue as Demo Guest (1-Click)", use_container_width=True):
            res = create_demo_guest_session(settings, db)
            _activate_auth_session(res)
            st.rerun()
        st.caption("Demo Guest spins up an isolated ephemeral workspace with zero signup required.")


if st.session_state.authenticated_user is None:
    render_auth_gate()
    st.stop()

SESSION_ID = st.session_state.session_id

# =================================================================================
# SIDEBAR
# =================================================================================
with st.sidebar:
    st.markdown('<div class="np-brand-title" style="font-size:1.55rem;">🧠 Neuroplexa AI</div>', unsafe_allow_html=True)
    st.caption("Multi-Model Agent & Memory Workspace")

    # ── Authenticated Account Card ────────────────────────────────
    cur_user = st.session_state.authenticated_user
    provider_label = {
        "local": "JWT Account",
        "supabase": "Supabase Auth",
        "guest": "Demo Guest",
    }.get(cur_user.get("provider", "local"), "Authenticated")

    safe_name = html.escape(cur_user.get("name", "User"))
    safe_sub = html.escape(cur_user.get("email", "")) if cur_user.get("provider") != "guest" else "Ephemeral Demo Session"
    mem_count = get_memory_count(SESSION_ID)

    st.markdown(
        f"""
        <div class="np-account-card">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                <span style="font-weight:600; font-size:0.92rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">👤 {safe_name}</span>
                <span class="np-pill" style="padding:2px 8px; font-size:0.7rem;">{provider_label}</span>
            </div>
            <div style="color:#9ca3af; font-size:0.77rem; margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{safe_sub}</div>
            <div style="color:#a5b4fc; font-size:0.74rem; margin-top:6px;">
                🧠 Memories: <b>{mem_count}</b> &nbsp;·&nbsp; ID: <code>{mask_session_id(SESSION_ID)}</code>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("🚪 Sign Out", use_container_width=True):
        audit_logger.log(SESSION_ID, "AUTH_LOGOUT", detail="User signed out cleanly.")
        st.session_state.authenticated_user = None
        st.session_state.auth_token = ""
        st.session_state.manual_name_set = False
        st.session_state.display_name = ""
        st.session_state.auth_attempts = 0
        st.session_state.messages = []
        st.session_state.trajectory = []
        st.session_state.session_id = generate_ephemeral_id()
        for cache_key in ["history_cache", "audit_cache", "audit_cache_my", "audit_cache_all"]:
            if cache_key in st.session_state:
                del st.session_state[cache_key]
        st.rerun()

    # ── Arena & Judge Settings ────────────────────────────────────
    contender_options = [
        "Gemini 3.5 Flash-Lite",
        "Groq GPT-OSS 120B",
        "Groq GPT-OSS 20B",
        "DeepSeek Flash",
        "Kimi K3",
    ]
    model_type_map = {
        "Gemini 3.5 Flash-Lite": "gemini",
        "Gemini 3.8 Flash": "gemini",
        "Gemini 2.5 Flash": "gemini",
        "Groq GPT-OSS 120B": "groq",
        "Groq GPT-OSS 20B": "groq-instant",
        "DeepSeek Flash": "deepseek-flash",
        "Kimi K3": "kimi-k3",
    }
    judge_options = [
        "Mistral AI (Impartial External Judge)",
        "Gemini 3.5 Flash-Lite (Analytical Judge)",
        "Groq GPT-OSS 120B (High-Speed Judge)",
        "🧑 Human Judge (You Decide!)",
    ]
    judge_map = {
        "Mistral AI (Impartial External Judge)": "mistral",
        "Gemini 3.5 Flash-Lite (Analytical Judge)": "gemini",
        "Gemini 3.8 Flash (Analytical Judge)": "gemini",
        "Gemini 2.5 Flash (Analytical Judge)": "gemini",
        "Groq GPT-OSS 120B (High-Speed Judge)": "groq",
        "🧑 Human Judge (You Decide!)": "human",
    }
    routing_options = [
        "⚡ Self-Routing Engine (Local, <1ms)",
        "🌐 Gemini 3.5 Flash-Lite (LLM Router)",
        "🚀 Groq GPT-OSS 120B (LLM Router)",
    ]
    routing_map = {
        "⚡ Self-Routing Engine (Local, <1ms)": "self",
        "🌐 Gemini 3.5 Flash-Lite (LLM Router)": "gemini",
        "🌐 Gemini 3.8 Flash (LLM Router)": "gemini",
        "🌐 Gemini 2.5 Flash (LLM Router)": "gemini",
        "🚀 Groq GPT-OSS 120B (LLM Router)": "groq",
    }

    with st.expander("⚔️ Arena & Judge Models", expanded=True):
        contender_a = st.selectbox(
            "Contender A",
            contender_options,
            index=0,
            help="First candidate model competing in Mixture-of-Agents.",
        )
        contender_b = st.selectbox(
            "Contender B",
            contender_options,
            index=1,
            help="Second candidate model competing in Mixture-of-Agents.",
        )
        candidate_a_type = model_type_map.get(contender_a, "gemini")
        candidate_b_type = model_type_map.get(contender_b, "groq")

        judge_choice = st.selectbox(
            "Evaluation Judge",
            judge_options,
            index=0,
            help="Select the AI judge to arbitrate the arena comparison, or choose Human Judge to evaluate directly."
        )
        selected_judge_type = judge_map.get(judge_choice, "mistral")

    with st.expander("🧭 Routing & Model Specs", expanded=False):
        routing_choice = st.selectbox(
            "Routing Engine",
            routing_options,
            index=0,
            help="Rule-based regex pre-router with negative-constraint guards (p50 ~0.014ms, 92.2% accuracy on 90-query eval set). Avoids external router LLM calls."
        )
        selected_routing_mode = routing_map.get(routing_choice, "self")

        st.markdown("**Contender Benchmarks:**")
        bench_data = []
        for m_name, stats in MODEL_BENCHMARKS.items():
            bench_data.append({
                "Model": m_name,
                "MMLU": stats.get("mmlu", "N/A"),
                "Math": stats.get("math", "N/A"),
                "Coding": stats.get("humaneval", "N/A"),
                "Speed": stats.get("speed", "N/A"),
            })
        st.dataframe(pd.DataFrame(bench_data), hide_index=True)

    with st.expander("📂 File Analysis & Web Tools", expanded=False):
        uploaded_file = st.file_uploader(
            "Upload document or code",
            type=["pdf", "txt", "py", "js", "html", "css"],
        )
        ask_about_file = False
        if uploaded_file:
            ask_about_file = st.checkbox(
                "📎 Query attached file",
                value=False,
                help="Check to direct your question to the uploaded file. Uncheck to chat normally with agent tools.",
            )
            if not ask_about_file:
                st.caption("ℹ️ File attached but inactive. Check above to query it.")

        search_query = st.text_input("Quick Google Search", placeholder="Search the web...", key="google_search")
        if st.button("🔍 Open Web Search", use_container_width=True):
            if search_query:
                encoded_query = quote_plus(search_query)
                st.link_button("Open Google Results", url=f"https://www.google.com/search?q={encoded_query}", use_container_width=True)
            else:
                st.warning("Enter a search query first.")

    # ── Security status pill ──────────────────────────────────────
    recent_blocks = [e for e in st.session_state.security_events if e.get("severity") == "BLOCK"]
    if recent_blocks:
        st.warning(f"🛡️ Guardrails: {len(recent_blocks)} threat(s) blocked")
    else:
        st.success("🛡️ Guardrails Active · 0 threats")

    with st.expander("📊 Live Stats & Reset", expanded=False):
        metrics = st.session_state.metrics
        col1, col2 = st.columns(2)
        col1.metric("Requests", metrics["total_requests"])
        col2.metric("Avg Latency", f"{metrics['average_latency']:.2f}s")
        if metrics.get("human_overrides", 0) > 0:
            st.metric("🔄 Human Overrides", metrics["human_overrides"])

        if metrics["total_requests"] > 0:
            tool_df = pd.DataFrame(list(metrics["tool_usage"].items()), columns=["Tool", "Count"])
            st.bar_chart(tool_df.set_index("Tool"), height=140)

        total_feedback = metrics["accuracy_feedback"]["👍"] + metrics["accuracy_feedback"]["👎"]
        if total_feedback > 0:
            positive_rate = (metrics["accuracy_feedback"]["👍"] / total_feedback) * 100
            st.metric("Positive Feedback", f"{positive_rate:.1f}%")

        if metrics.get("last_query_details"):
            st.json(metrics["last_query_details"])

        if st.button("🗑️ Clear Chat & Memory", use_container_width=True):
            clear_memory(session_id=SESSION_ID)
            for cache_key in ["history_cache", "audit_cache", "audit_cache_my", "audit_cache_all"]:
                if cache_key in st.session_state:
                    del st.session_state[cache_key]
            if "file_cache" in st.session_state:
                st.session_state.file_cache = {}
            st.session_state.messages = []
            st.session_state.trajectory = []
            st.session_state.security_events = []
            st.session_state.metrics = {
                "total_requests": 0,
                "tool_usage": {"Comparison": 0, "Image Gen": 0, "Web Search": 0, "File Analysis": 0},
                "total_latency": 0.0, "average_latency": 0.0,
                "accuracy_feedback": {"👍": 0, "👎": 0},
                "human_overrides": 0,
                "last_query_details": {},
            }
            st.rerun()


# =================================================================================
# MAIN TABS
# =================================================================================
chat_tab, history_tab, security_tab = st.tabs(["💬 Chat", "📜 History", "🔒 Security"])

with history_tab:
    render_history_tab()

with security_tab:
    render_security_tab()


# =================================================================================
# CHAT TAB
# =================================================================================
def _apply_arena_winner_override(
    message: dict,
    swapped_text: str,
    new_mem: str,
    session_id: str,
    toast_msg: str,
    updated_comp_data: dict | None = None,
    count_accuracy_downvote: bool = False,
) -> None:
    """Persist a human Arena winner selection or override into session state and vector memory."""
    message["text"] = swapped_text
    message["memory_text"] = new_mem
    message["audio_bytes"] = None
    message["is_overridden"] = True
    if updated_comp_data is not None:
        message["comparison_data"] = updated_comp_data
    save_memory(role="assistant", content=new_mem, session_id=session_id)
    if "history_cache" in st.session_state:
        del st.session_state["history_cache"]
    if "metrics" in st.session_state:
        st.session_state.metrics["human_overrides"] = st.session_state.metrics.get("human_overrides", 0) + 1
        if count_accuracy_downvote and "accuracy_feedback" in st.session_state.metrics:
            st.session_state.metrics["accuracy_feedback"]["👎"] += 1
    st.toast(toast_msg)
    st.rerun()


def _swap_comparison_payload(comp_data: dict, swapped_text: str, new_mem: str) -> dict:
    """Return a copy of comp_data with winner and loser slots exchanged."""
    return {
        **comp_data,
        "display": swapped_text,
        "memory_text": new_mem,
        "winner_name": comp_data.get("loser_name"),
        "winner_model": comp_data.get("loser_model"),
        "winner_answer": comp_data.get("loser_answer"),
        "loser_name": comp_data.get("winner_name"),
        "loser_model": comp_data.get("winner_model"),
        "loser_answer": comp_data.get("winner_answer"),
    }


with chat_tab:
    _esc_ca = html.escape(str(contender_a))
    _esc_cb = html.escape(str(contender_b))
    _esc_judge = html.escape(str(judge_choice.split(" (")[0]))
    _esc_route = html.escape(str(routing_choice.split(" (")[0]))
    st.markdown(
        f'<div class="np-topbar">'
        f'<div class="np-topbar-title">🧠 Neuroplexa AI Workspace</div>'
        f'<div class="np-arena-group">'
        f'<span class="np-model-code">⚔️ {_esc_ca} vs {_esc_cb}</span>'
        f'<span class="np-badge-judge">⚖️ {_esc_judge}</span>'
        f'<span class="np-model-code">🧭 {_esc_route}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Empty-state starter prompt chips for 1-click exploration
    if not st.session_state.messages:
        st.markdown("#### ✨ Quick-Start Examples")
        st.caption("Click any capability below to run it end-to-end, or type your own prompt at the bottom.")
        starter_cols = st.columns(4)
        starters = [
            ("⚡ Code & Compare", "Write a concise Python function for binary search with edge-case tests"),
            ("🌐 Live Web Search", "/search latest breakthroughs in multimodal AI 2026"),
            ("🎨 Image Synthesis", "/image minimalist isometric cloud server architecture"),
            ("🛡️ Security & Crypto", "Explain HMAC-SHA256 identity scoping and Luhn validation in 4 bullets"),
        ]
        for idx, (btn_label, sample_prompt) in enumerate(starters):
            with starter_cols[idx]:
                if st.button(btn_label, key=f"starter_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = sample_prompt
                    st.rerun()

    # Render existing messages
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            if "text" in message:
                comp_data = message.get("comparison_data") if message["role"] == "assistant" else None
                has_pair = (
                    isinstance(comp_data, dict)
                    and bool(comp_data.get("winner_answer"))
                    and bool(comp_data.get("loser_answer"))
                )
                is_human_mode = False

                if has_pair:
                    raw_w_name = str(comp_data.get("winner_name", "Candidate A"))
                    raw_l_name = str(comp_data.get("loser_name", "Candidate B"))
                    w_name = html.escape(raw_w_name)
                    w_model = html.escape(str(comp_data.get("winner_model", "")))
                    l_name = html.escape(raw_l_name)
                    l_model = html.escape(str(comp_data.get("loser_model", "")))
                    is_overridden = bool(message.get("is_overridden", False))
                    is_human_mode = bool(comp_data.get("is_human_judge")) and not is_overridden
                    judge_src = html.escape(str(comp_data.get("judge_source", "Arbitration Judge")))
                    judge_txt = str(comp_data.get("judgment", "")).strip()

                    w_model_html = f'<span class="np-model-code">{w_model}</span>' if w_model else ""
                    l_model_html = f'<span class="np-model-code">{l_model}</span>' if l_model else ""

                    if is_human_mode:
                        st.markdown(
                            f'<div class="np-arena-strip">'
                            f'<div class="np-arena-group">'
                            f'<span class="np-badge-win">Candidate A · {w_name}</span>{w_model_html}'
                            f'<span style="color:#64748b;font-size:0.78rem;font-weight:600;">vs</span>'
                            f'<span class="np-badge-alt">Candidate B · {l_name}</span>{l_model_html}'
                            f'</div>'
                            f'<span class="np-badge-judge">🧑‍⚖️ Human Judge · Awaiting Your Vote</span>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        col_win, col_alt = st.columns(2, gap="medium")
                        with col_win:
                            st.markdown(
                                f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:0.4rem;">'
                                f'<span class="np-badge-win">Candidate A · {w_name}</span>{w_model_html}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            with st.container(border=True, height=340):
                                st.markdown(comp_data["winner_answer"])
                            if st.button(f"🏆 Choose {raw_w_name} as Winner", key=f"human_judge_a_{i}", use_container_width=True):
                                swapped_text, new_mem = promote_candidate_as_winner("A", comp_data)
                                _apply_arena_winner_override(
                                    message,
                                    swapped_text,
                                    new_mem,
                                    SESSION_ID,
                                    toast_msg=f"✅ {raw_w_name} declared as winner!",
                                    updated_comp_data={**comp_data, "display": swapped_text, "memory_text": new_mem},
                                )

                        with col_alt:
                            st.markdown(
                                f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:0.4rem;">'
                                f'<span class="np-badge-alt">Candidate B · {l_name}</span>{l_model_html}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                            with st.container(border=True, height=340):
                                st.markdown(comp_data["loser_answer"])
                            if st.button(f"🏆 Choose {raw_l_name} as Winner", key=f"human_judge_b_{i}", use_container_width=True):
                                swapped_text, new_mem = promote_candidate_as_winner("B", comp_data)
                                _apply_arena_winner_override(
                                    message,
                                    swapped_text,
                                    new_mem,
                                    SESSION_ID,
                                    toast_msg=f"✅ {raw_l_name} declared as winner!",
                                    updated_comp_data=_swap_comparison_payload(comp_data, swapped_text, new_mem),
                                )
                    else:
                        override_badge = '<span class="np-badge-win">✅ Human Override</span>' if is_overridden else ""
                        st.markdown(
                            f'<div class="np-arena-strip">'
                            f'<div class="np-arena-group">'
                            f'<span class="np-badge-win">🏆 Winner · {w_name}</span>{w_model_html}'
                            f'<span style="color:#64748b;font-size:0.78rem;font-weight:600;">vs</span>'
                            f'<span class="np-badge-alt">🥈 Runner-up · {l_name}</span>{l_model_html}'
                            f'</div>'
                            f'<div class="np-arena-group">{override_badge}<span class="np-badge-judge">⚖️ {judge_src}</span></div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        t_win, t_alt, t_judge, t_split = st.tabs([
                            f"🏆 Winner · {raw_w_name}",
                            f"🥈 Alternative · {raw_l_name}",
                            "⚖️ Judge Verdict",
                            "⚔️ Split View",
                        ])
                        with t_win:
                            with st.container(border=True):
                                st.markdown(comp_data["winner_answer"])
                        with t_alt:
                            with st.container(border=True):
                                st.markdown(comp_data["loser_answer"])
                        with t_judge:
                            if judge_txt:
                                with st.container(border=True):
                                    st.markdown(
                                        f'<div style="display:flex;align-items:center;justify-content:space-between;'
                                        f'margin-bottom:0.75rem;padding-bottom:0.55rem;border-bottom:1px solid rgba(148,163,184,0.16);">'
                                        f'<span class="np-badge-judge">⚖️ Judge Evaluation · {judge_src}</span>'
                                        f'</div>',
                                        unsafe_allow_html=True,
                                    )
                                    st.markdown(judge_txt)
                            else:
                                st.caption("No detailed judge evaluation was recorded for this turn.")
                        with t_split:
                            col_win, col_alt = st.columns(2, gap="medium")
                            with col_win:
                                st.markdown(
                                    f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:0.4rem;">'
                                    f'<span class="np-badge-win">🏆 Winner · {w_name}</span>{w_model_html}'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                                with st.container(border=True, height=340):
                                    st.markdown(comp_data["winner_answer"])
                            with col_alt:
                                st.markdown(
                                    f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:0.4rem;">'
                                    f'<span class="np-badge-alt">🥈 Alternative · {l_name}</span>{l_model_html}'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                                with st.container(border=True, height=340):
                                    st.markdown(comp_data["loser_answer"])
                else:
                    st.markdown(message["text"])

                if message["role"] == "assistant":
                    copy_target = comp_data.get("winner_answer", message["text"]) if has_pair else message["text"]
                    audio_bytes = message.get("audio_bytes")
                    if audio_bytes:
                        st.audio(audio_bytes, format="audio/mp3")

                    if has_pair and not is_human_mode:
                        c1, c2, c3, _spacer = st.columns([1.05, 1.15, 1.75, 2.05], gap="small")
                    else:
                        c1, c2, _spacer = st.columns([1.05, 1.15, 3.8], gap="small")
                        c3 = None

                    with c1:
                        if st.button("🔊 New Audio" if audio_bytes else "🎧 Listen", key=f"listen_btn_{i}", use_container_width=True):
                            with st.spinner("Generating audio..."):
                                new_audio = generate_audio_from_text(copy_target)
                                if new_audio:
                                    st.session_state.messages[i]["audio_bytes"] = new_audio
                                    st.rerun()
                                else:
                                    st.error("Audio unavailable.")
                    with c2:
                        create_copy_button(copy_target, button_key=f"text_copy_{i}")

                    if c3 is not None:
                        with c3:
                            if not message.get("is_overridden", False):
                                if st.button(
                                    "🔄 Promote Alternative",
                                    key=f"promote_btn_{i}",
                                    use_container_width=True,
                                    help="Override the judge and promote the alternative response as winner in memory.",
                                ):
                                    swapped_text, new_mem = swap_comparison_response(message["text"], comp_data)
                                    _apply_arena_winner_override(
                                        message,
                                        swapped_text,
                                        new_mem,
                                        SESSION_ID,
                                        toast_msg="✅ Alternative response promoted to winner! Vector memory updated.",
                                        updated_comp_data=_swap_comparison_payload(comp_data, swapped_text, new_mem),
                                        count_accuracy_downvote=True,
                                    )
                            else:
                                st.markdown(
                                    '<div style="height:38px;display:flex;align-items:center;padding:0 12px;'
                                    'border-radius:10px;background:rgba(16,185,129,0.10);'
                                    'border:1px solid rgba(52,211,153,0.3);color:#34d399;'
                                    'font-size:0.82rem;font-weight:600;white-space:nowrap;">'
                                    '✅ Promoted Override</div>',
                                    unsafe_allow_html=True,
                                )

            if "image_bytes" in message:
                st.image(Image.open(BytesIO(message["image_bytes"])),
                         caption=message.get("caption"))
                st.download_button(
                    label="⬇️ Download Image", data=message["image_bytes"],
                    file_name=f"generated_image_{i}.png", mime="image/png",
                    key=f"download_btn_{i}",
                )

    # ── Agent runner (synchronous, compatible with LangGraph 0.0.30 & 1.x) ────
    def run_agent_and_capture_trajectory_sync(agent, inputs):
        trace_steps     = []
        final_response  = None
        memory_text     = None
        tool_used       = "N/A"
        comparison_data = None

        try:
            for step_chunk in agent.stream(inputs):
                if not isinstance(step_chunk, dict):
                    continue
                for node_name, output in step_chunk.items():
                    if node_name == "__end__":
                        continue
                    trace_steps.append({
                        "name":   node_name,
                        "input":  {"query": inputs.get("query")},
                        "output": output,
                    })
                    if   node_name == "comparison_chat": tool_used = "Comparison"
                    elif node_name == "image_generator": tool_used = "Image Gen"
                    elif node_name == "web_search":      tool_used = "Web Search"

                    if isinstance(output, dict):
                        if "final_response" in output and output["final_response"] is not None:
                            final_response = output["final_response"]
                        if "memory_text" in output and output["memory_text"] is not None:
                            memory_text = output["memory_text"]
                        if "comparison_data" in output and output["comparison_data"] is not None:
                            comparison_data = output["comparison_data"]
        except Exception as stream_err:
            logging.warning(f"agent.stream encountered warning ({stream_err}), verifying output...")

        # Robust execution guarantee: if final_response was not captured via stream, invoke directly!
        if final_response is None:
            logging.info("Falling back to agent.invoke to ensure complete response...")
            try:
                direct_output = agent.invoke(inputs)
                if isinstance(direct_output, dict):
                    final_response  = direct_output.get("final_response")
                    memory_text     = direct_output.get("memory_text")
                    comparison_data = direct_output.get("comparison_data")
                    if not tool_used or tool_used == "N/A":
                        route = direct_output.get("route", "")
                        if route == "comparison_chat": tool_used = "Comparison"
                        elif route == "image_generator": tool_used = "Image Gen"
                        elif route == "web_search": tool_used = "Web Search"
            except Exception as invoke_err:
                logging.error(f"agent.invoke error: {invoke_err}")
                final_response = f"### ⚠️ Execution Error\n\nThe multi-agent system encountered an unexpected error: `{invoke_err}`"

        if memory_text is None and isinstance(final_response, str):
            memory_text = final_response

        return final_response, trace_steps, tool_used, memory_text, comparison_data

    def pretty_print_dict(d):
        def safe_converter(o):
            if isinstance(o, (Image.Image, bytes)):
                return f"<{type(o).__name__} object>"
            return str(o)
        if not isinstance(d, dict):
            return f"```\n{str(d)}\n```"
        return "```json\n" + json.dumps(d, indent=2, default=safe_converter) + "\n```"

    # ── Chat input (supports both typed input and starter chips) ──
    chat_prompt = st.chat_input("Ask a question, request an image, or upload a file...")
    starter_prompt = st.session_state.pop("pending_prompt", None)
    if prompt := (chat_prompt or starter_prompt):
        SESSION_ID = st.session_state.session_id

        # ════════════════════════════════════════════════════════
        # SECURITY GATE — INPUT GUARD
        # ════════════════════════════════════════════════════════
        input_result = input_guard.validate(prompt)

        audit_logger.log(
            session_id = SESSION_ID,
            event_type = input_result.event_type,
            detail     = input_result.reason or "Input accepted.",
            findings   = input_result.findings,
        )
        st.session_state.security_events.append({
            "event_type": input_result.event_type,
            "severity":   "BLOCK" if not input_result.passed else "INFO",
            "detail":     input_result.reason,
        })

        if not input_result.passed:
            friendly = {
                "PROMPT_INJECTION": "🚫 That request looks like a policy violation. Please rephrase.",
                "INPUT_TOO_LONG":   f"✂️ Your message is too long (max {input_guard.MAX_QUERY_LEN} chars). Please shorten it.",
                "GIBBERISH_INPUT":  "🤔 That doesn't look like a valid question. Could you rephrase?",
                "EMPTY_INPUT":      "💬 Please enter a message.",
            }
            st.warning(friendly.get(input_result.event_type,
                                    "⚠️ Request could not be processed. Please try again."))
            st.stop()

        # Use the sanitised query from here on
        clean_prompt = input_result.clean_text

        # ════════════════════════════════════════════════════════
        # PROCEED WITH CLEAN PROMPT
        # ════════════════════════════════════════════════════════
        st.session_state.messages.append({"role": "user", "text": clean_prompt})
        with st.chat_message("user"):
            st.markdown(clean_prompt)

        for cache_key in ["history_cache", "audit_cache"]:
            if cache_key in st.session_state:
                del st.session_state[cache_key]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                start_time    = time.time()
                tool_used_key = ""

                # ── PATH 1: File Analysis ─────────────────────
                if uploaded_file and ask_about_file:
                    tool_used_key = "File Analysis"
                    try:
                        file_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
                        file_hash  = hashlib.sha256(file_bytes).hexdigest()

                        if "file_cache" not in st.session_state:
                            st.session_state.file_cache = {}

                        if file_hash in st.session_state.file_cache:
                            file_text = st.session_state.file_cache[file_hash]
                        else:
                            file_text = extract_file_text(
                                file_bytes=file_bytes,
                                file_type=getattr(uploaded_file, "type", ""),
                                file_name=getattr(uploaded_file, "name", ""),
                                warn_callback=st.warning,
                                info_callback=st.info,
                            )
                            st.session_state.file_cache[file_hash] = file_text

                        # Build chat history from prior messages (excluding current turn)
                        chat_history = []
                        for msg in st.session_state.messages[:-1]:
                            if msg["role"] == "user":
                                chat_history.append(HumanMessage(content=msg["text"]))
                            elif msg["role"] == "assistant":
                                assistant_content = msg.get("memory_text") or msg.get("text", "")
                                if assistant_content:
                                    chat_history.append(AIMessage(content=assistant_content))

                        raw_stream    = file_analysis_tool(clean_prompt, file_text, google_api_key, history=chat_history)
                        guarded       = guarded_stream(raw_stream, session_id=SESSION_ID, holdback_chars=64)
                        full_response = st.write_stream(guarded)

                        if "[Response blocked" in full_response:
                            st.caption("🛡️ *Potentially harmful response was blocked by OutputGuard.*")
                        elif "[REDACTED:" in full_response:
                            st.caption("🛡️ *Some sensitive content was automatically redacted.*")
                            save_memory(role="user", content=clean_prompt, session_id=SESSION_ID)
                            save_memory(role="assistant", content=full_response, session_id=SESSION_ID)
                        else:
                            save_memory(role="user", content=clean_prompt, session_id=SESSION_ID)
                            save_memory(role="assistant", content=full_response, session_id=SESSION_ID)

                        st.session_state.messages.append(
                            {"role": "assistant", "text": full_response, "memory_text": full_response, "audio_bytes": None}
                        )
                    except Exception as e:
                        st.error(f"❌ Error during file analysis: {e}")
                        st.session_state.messages.append(
                            {"role": "assistant", "text": f"Error: Failed to analyze file: {e}", "audio_bytes": None}
                        )

                # ── PATH 2: Agent Execution ───────────────────
                else:
                    agent = build_agent(
                        google_api_key, groq_api_key, pollinations_token,
                        tavily_api_key, mistral_api_key,
                        deepseek_api_key=deepseek_api_key,
                        kimi_api_key=kimi_api_key,
                        candidate_a_type=candidate_a_type,
                        candidate_b_type=candidate_b_type,
                        judge_type=selected_judge_type,
                        routing_mode=selected_routing_mode,
                    )

                    # Build chat history from prior messages (excluding current turn)
                    # Assistant turns use distilled memory_text if present, avoiding judge evaluation pollution
                    chat_history = []
                    for msg in st.session_state.messages[:-1]:
                        if msg["role"] == "user":
                            chat_history.append(HumanMessage(content=msg["text"]))
                        elif msg["role"] == "assistant":
                            assistant_content = msg.get("memory_text") or msg.get("text", "")
                            if assistant_content:
                                chat_history.append(AIMessage(content=assistant_content))

                    # Retrieve memory once before execution
                    memory_context = retrieve_relevant_memory(clean_prompt, session_id=SESSION_ID)

                    inputs = {
                        "query":            clean_prompt,
                        "history":          chat_history,
                        "session_id":       SESSION_ID,
                        "memory_context":   memory_context,
                        "candidate_a_type": candidate_a_type,
                        "candidate_b_type": candidate_b_type,
                        "judge_type":       selected_judge_type,
                        "routing_mode":     selected_routing_mode,
                    }

                    try:
                        final_response, trace_steps, tool_used_key, memory_text, comparison_data = (
                            run_agent_and_capture_trajectory_sync(agent, inputs)
                        )
                    except Exception as e:
                        logging.error(f"Agent execution error: {e}")
                        final_response = {"error": f"Agent encountered an unexpected failure: {e}"}
                        trace_steps = []
                        tool_used_key = "Error"
                        memory_text = None
                        comparison_data = None

                    st.session_state.trajectory.append(
                        {"prompt": clean_prompt, "steps": trace_steps}
                    )

                    if isinstance(final_response, str):
                        # Output guard
                        out_result     = output_guard.validate(final_response)
                        final_response = out_result.clean_text

                        if out_result.event_type not in ("OUTPUT_PASSED",):
                            audit_logger.log(SESSION_ID, out_result.event_type,
                                             detail=out_result.reason,
                                             findings=out_result.findings)
                            st.session_state.security_events.append({
                                "event_type": out_result.event_type,
                                "severity":   "WARN" if out_result.passed else "BLOCK",
                                "detail":     out_result.reason,
                            })

                        if not out_result.passed:
                            st.error("🚫 Response blocked by content policy.")
                        else:
                            st.markdown(final_response)
                            if out_result.event_type == "OUTPUT_REDACTED":
                                st.caption("🛡️ *Some sensitive content was automatically redacted.*")

                            # Only save memory if response was not blocked and succeeded without error
                            # Use distilled memory_text (e.g. "[Gemini]: ...") instead of raw MoA output
                            if "### ⚠️ Both Candidate Models Failed" not in final_response and not final_response.startswith("### ⚠️ Execution Error"):
                                assistant_memory = memory_text or final_response
                                save_memory(role="user", content=clean_prompt, session_id=SESSION_ID)
                                save_memory(role="assistant", content=assistant_memory, session_id=SESSION_ID)

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "text": final_response,
                                "memory_text": memory_text,
                                "audio_bytes": None,
                                "comparison_data": comparison_data,
                                "is_overridden": False,
                            }
                        )

                    elif isinstance(final_response, dict) and "image" in final_response:
                        img_data = final_response["image"]
                        buf      = BytesIO()
                        img_data.save(buf, format="PNG")
                        byte_im  = buf.getvalue()
                        st.image(byte_im, caption=final_response.get("caption", clean_prompt))
                        save_memory(role="user", content=clean_prompt, session_id=SESSION_ID)
                        save_memory(role="assistant", content=f"Image generated for prompt: {clean_prompt}", session_id=SESSION_ID)
                        st.session_state.messages.append({
                            "role":        "assistant",
                            "image_bytes": byte_im,
                            "text":        f"Image generated for: *{clean_prompt}*",
                            "caption":     final_response.get("caption", clean_prompt),
                            "memory_text": f"Image generated for: {clean_prompt}",
                        })

                    else:
                        error_msg = (
                            final_response.get("error", "An unknown error occurred.")
                            if isinstance(final_response, dict) else str(final_response)
                        )
                        st.markdown(f"**Error:** {error_msg}")
                        st.session_state.messages.append(
                            {"role": "assistant", "text": f"Error: {error_msg}", "audio_bytes": None}
                        )

                # Metrics update
                end_time = time.time()
                latency  = end_time - start_time
                metrics  = st.session_state.metrics
                metrics["total_requests"] += 1
                if tool_used_key and tool_used_key in metrics["tool_usage"]:
                    metrics["tool_usage"][tool_used_key] += 1
                metrics["total_latency"]      += latency
                metrics["average_latency"]     = (metrics["total_latency"]
                                                  / metrics["total_requests"])
                metrics["last_query_details"]  = {
                    "timestamp":       datetime.now().isoformat(),
                    "prompt":          clean_prompt,
                    "tool_used":       tool_used_key,
                    "latency_seconds": round(latency, 2),
                    "security_status": input_result.event_type,
                }
                st.rerun()

    # ── Trajectory Debug ──────────────────────────────────────────
    if st.session_state.trajectory:
        with st.expander("🕵️ Agent Trajectory (Debug View)", expanded=False):
            for run in reversed(st.session_state.trajectory):
                prompt_label = html.escape(str(run.get('prompt', 'N/A')))
                st.markdown(f"#### Prompt: *'{prompt_label}'*")
                for step in run.get("steps", []):
                    st.markdown(f"##### 🎬 Step: `{step.get('name', 'Unknown')}`")
                    c_in, c_out = st.columns(2)
                    with c_in:
                        st.markdown("**Input:**")
                        st.markdown(pretty_print_dict(step.get("input", {})))
                    with c_out:
                        st.markdown("**Output:**")
                        st.markdown(pretty_print_dict(step.get("output", {})))
                st.markdown("---")

    # ── Feedback ──────────────────────────────────────────────────
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        last_idx = len(st.session_state.messages) - 1
        if f"feedback_{last_idx}" not in st.session_state:
            st.write("Rate this answer:")
            c1, c2, c3 = st.columns([1, 1, 10])
            if c1.button("👍", key=f"good_{last_idx}"):
                st.session_state.metrics["accuracy_feedback"]["👍"] += 1
                st.session_state[f"feedback_{last_idx}"] = "given"
                st.toast("Feedback recorded!")
                st.rerun()
            if c2.button("👎", key=f"bad_{last_idx}"):
                st.session_state.metrics["accuracy_feedback"]["👎"] += 1
                st.session_state[f"feedback_{last_idx}"] = "given"
                st.toast("Feedback recorded!")
                st.rerun()