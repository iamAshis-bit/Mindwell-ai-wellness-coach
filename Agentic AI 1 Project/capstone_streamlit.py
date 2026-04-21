# =============================================================================
# MindWell — Mental Health & Wellness Coach
# capstone_streamlit.py  |  Streamlit UI
# =============================================================================

import uuid
import streamlit as st
from langchain_openai import ChatOpenAI
from agent import build_knowledge_base, build_nodes, build_graph, ask

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MindWell — Wellness Coach",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { margin: 0; font-size: 2rem; }
    .main-header p  { margin: 0.3rem 0 0; opacity: 0.9; font-size: 1rem; }

    .chat-user {
        background: #e8f4fd;
        border-left: 4px solid #667eea;
        padding: 0.8rem 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .chat-assistant {
        background: #f0faf5;
        border-left: 4px solid #43b97f;
        padding: 0.8rem 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .meta-badge {
        font-size: 0.72rem;
        color: #888;
        margin-top: 0.3rem;
    }
    .crisis-box {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 0.8rem;
        margin-bottom: 1rem;
    }
    div[data-testid="stSidebar"] { background: #1a1a2e; }
    div[data-testid="stSidebar"] * { color: #e0e0e0 !important; }
    div[data-testid="stSidebar"] h2, div[data-testid="stSidebar"] h3 { color: #a78bfa !important; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# CACHED RESOURCES — built once per session
# =============================================================================

@st.cache_resource(show_spinner="🧠 Loading MindWell AI engine…")
def load_agent():
    import os
    api_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3, openai_api_key=api_key)
    embedder, collection = build_knowledge_base()
    nodes = build_nodes(embedder, collection, llm)
    app = build_graph(nodes)
    return app


# =============================================================================
# SESSION STATE INIT
# =============================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "user_name" not in st.session_state:
    st.session_state.user_name = ""

if "mood_history" not in st.session_state:
    st.session_state.mood_history = []


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:
    st.markdown("## 🧠 MindWell")
    st.markdown("*Your compassionate AI wellness companion*")
    st.divider()

    st.markdown("### 📚 Knowledge Base Topics")
    topics = [
        "😰 Understanding Anxiety",
        "💙 Depression Awareness",
        "🧘 Mindfulness & Meditation",
        "😴 Sleep Hygiene",
        "⚡ Stress Management",
        "💪 Building Resilience",
        "❤️ Healthy Relationships",
        "🥗 Nutrition & Mental Health",
        "🏃 Exercise & Mental Health",
        "🆘 When to Seek Help",
        "📔 Mood Tracking & Journaling",
        "🚨 Crisis Resources & Safety",
    ]
    for t in topics:
        st.markdown(f"- {t}")

    st.divider()
    st.markdown("### 🕐 DateTime Tool")
    st.markdown(
        "Ask me to check the current time, schedule wellness check-ins, "
        "or calculate days until an event."
    )
    st.divider()

    if st.button("🔄 New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.user_name = ""
        st.session_state.mood_history = []
        st.rerun()

    st.divider()
    st.markdown(
        """<div class="crisis-box">
        🆘 <b>Crisis?</b><br>
        🇮🇳 iCall: <b>9152987821</b><br>
        🇺🇸 988 Lifeline: <b>988</b><br>
        🇬🇧 Samaritans: <b>116 123</b>
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption("⚠️ MindWell is a supportive AI tool, not a substitute for professional mental health care.")


# =============================================================================
# MAIN CHAT UI
# =============================================================================

st.markdown("""
<div class="main-header">
    <h1>🧠 MindWell — Wellness Coach</h1>
    <p>A compassionate, evidence-based AI companion for your mental health journey.</p>
</div>
""", unsafe_allow_html=True)

# Display conversation history
if not st.session_state.messages:
    st.info(
        "👋 **Hi! I'm MindWell.** I'm here to support your mental health and wellbeing. "
        "You can ask me about anxiety, depression, sleep, stress, mindfulness, relationships, "
        "nutrition, exercise — or just tell me how you're feeling today. "
        "*(You can also tell me your name and I'll remember it!)*"
    )

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f'<div class="chat-user">🧑 <b>You</b><br>{msg["content"]}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="chat-assistant">🧠 <b>MindWell</b><br>{msg["content"]}</div>',
            unsafe_allow_html=True,
        )
        if msg.get("meta"):
            st.markdown(
                f'<div class="meta-badge">📍 Route: {msg["meta"].get("route","")} | '
                f'✅ Faithfulness: {msg["meta"].get("faithfulness", 1.0):.2f} | '
                f'📂 Sources: {", ".join(msg["meta"].get("sources", []))}</div>',
                unsafe_allow_html=True,
            )

# ── Input box ──────────────────────────────────────────────────────────────────
col1, col2 = st.columns([5, 1])
with col1:
    user_input = st.chat_input("How are you feeling today? Ask me anything…")

# ── Quick-start prompt buttons ─────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("**💡 Quick starts:**")
    quick_cols = st.columns(3)
    quick_prompts = [
        "What are some techniques to manage anxiety?",
        "How can I improve my sleep?",
        "What is the current time and date?",
        "How does exercise help with depression?",
        "Tell me about mindfulness meditation.",
        "Schedule a wellness check-in at 8 PM.",
    ]
    for i, qp in enumerate(quick_prompts):
        with quick_cols[i % 3]:
            if st.button(qp, key=f"quick_{i}", use_container_width=True):
                user_input = qp


# =============================================================================
# AGENT INVOCATION
# =============================================================================

if user_input:
    app = load_agent()

    # Store user message
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.spinner("MindWell is thinking…"):
        result = ask(app, user_input, st.session_state.thread_id)

    answer = result.get("answer", "I'm sorry, something went wrong. Please try again.")
    route = result.get("route", "")
    faithfulness = result.get("faithfulness", 1.0)
    sources = result.get("sources", [])

    # Track user name
    if result.get("user_name"):
        st.session_state.user_name = result["user_name"]

    # Track mood history
    if result.get("mood_score") is not None:
        from datetime import datetime
        st.session_state.mood_history.append({
            "time": datetime.now().strftime("%H:%M"),
            "score": result["mood_score"],
        })

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "meta": {"route": route, "faithfulness": faithfulness, "sources": sources},
    })
    st.rerun()


# =============================================================================
# MOOD CHART (shown when data exists)
# =============================================================================

if len(st.session_state.mood_history) >= 2:
    import pandas as pd
    st.divider()
    st.markdown("### 📊 Your Mood This Session")
    df = pd.DataFrame(st.session_state.mood_history)
    df = df.set_index("time")
    st.line_chart(df["score"], use_container_width=True)
    st.caption("Mood scores you shared during this conversation (1 = very low, 10 = excellent)")
