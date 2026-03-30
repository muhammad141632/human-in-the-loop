"""
app.py — Research Agent Pro (Streamlit UI)
Human-in-the-Loop agent with approval gates rendered as interactive Streamlit widgets.
"""

import os
import json
import uuid
from datetime import datetime
from dotenv import load_dotenv

import streamlit as st
from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun, ArxivQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Research Agent Pro",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.stApp { background: linear-gradient(135deg, #0d1117 0%, #161b22 60%, #0d1117 100%); }

.main-title {
    text-align: center;
    font-size: 2.6em; font-weight: 900;
    background: linear-gradient(90deg, #58a6ff, #bc8cff, #58a6ff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 4px;
}
.subtitle { text-align: center; color: #8b949e; margin-bottom: 28px; font-size: 1.05em; }

/* HITL banner */
.hitl-banner {
    background: linear-gradient(135deg, rgba(88,166,255,0.15), rgba(188,140,255,0.15));
    border: 1px solid rgba(88,166,255,0.5);
    border-radius: 14px; padding: 20px 24px; margin: 16px 0;
}
.hitl-title { color: #58a6ff; font-size: 1.15em; font-weight: 700; margin-bottom: 8px; }
.hitl-tool  { color: #bc8cff; font-weight: 600; }
.hitl-args  {
    background: #0d1117; border-radius: 8px; padding: 10px 14px;
    font-family: monospace; font-size: 0.88em; color: #e6edf3;
    border: 1px solid rgba(88,166,255,0.3); margin: 10px 0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    border-right: 1px solid #30363d;
}

/* Chat messages */
.stChatMessage { border-radius: 14px; margin: 6px 0; }

/* Buttons */
.stButton > button {
    border-radius: 10px; font-weight: 600;
    transition: all 0.2s ease;
}

/* Stat card */
.stat-card {
    background: rgba(88,166,255,0.08);
    border: 1px solid rgba(88,166,255,0.2);
    border-radius: 12px; padding: 12px 16px; margin: 6px 0;
    color: #e6edf3;
}
.stat-val  { font-size: 1.8em; font-weight: 700; color: #58a6ff; }
.stat-lbl  { font-size: 0.82em; color: #8b949e; }

/* Log entries */
.log-entry {
    font-size: 0.82em; color: #8b949e;
    padding: 3px 0; border-bottom: 1px solid #21262d;
}
</style>
""", unsafe_allow_html=True)

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME  = os.getenv("MODEL_NAME",    "qwen3.5:cloud")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.5"))
MAX_TURNS   = int(os.getenv("MAX_TURNS",     "10"))
DB_PATH     = os.getenv("CHECKPOINT_DB",     "checkpoints.db")

SYSTEM_PROMPT = (
    "You are Research Agent Pro — an expert research assistant with access to "
    "web search (DuckDuckGo), Wikipedia, and Arxiv. "
    "Answer research questions accurately and thoroughly. "
    "Choose the best tool: DuckDuckGo for current events/news, "
    "Wikipedia for background facts, Arxiv for academic/scientific papers. "
    "Synthesize results across tools when needed. Cite sources when relevant."
)

TOOL_LABELS = {
    "duckduckgo_search": ("🔍", "DuckDuckGo Web Search"),
    "wikipedia":         ("📖", "Wikipedia Lookup"),
    "arxiv":             ("📄", "Arxiv Paper Search"),
}

# ── Session state defaults ────────────────────────────────────────────────────
defaults = {
    "messages":       [],
    "thread_id":      str(uuid.uuid4()),
    "total_queries":  0,
    "audit_log":      [],
    "start_time":     datetime.now(),
    "pending_state":  None,
    "hitl_active":    False,
    "hitl_tool":      None,
    "hitl_args":      {},
    "hitl_edit_val":  "",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── LLM + tools (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def build_agent():
    llm       = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)
    web       = DuckDuckGoSearchRun()
    wiki      = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=3))
    arx       = ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=3))
    saver     = MemorySaver()
    agent     = create_react_agent(
        model=llm,
        tools=[web, wiki, arx],
        prompt=SYSTEM_PROMPT,
        checkpointer=saver,
        interrupt_before=["tools"],
    )
    return agent

agent = build_agent()

# ── Helpers ───────────────────────────────────────────────────────────────────
def get_config():
    return {"configurable": {"thread_id": st.session_state.thread_id}}

def log_action(action: str, tool: str, decision: str):
    st.session_state.audit_log.append({
        "time":     datetime.now().strftime("%H:%M:%S"),
        "action":   action,
        "tool":     tool,
        "decision": decision,
    })

def do_first_invoke(question: str):
    """Send user message to agent — MemorySaver handles full history via thread_id."""
    try:
        state = agent.invoke(
            {"messages": [HumanMessage(content=question)]},
            config=get_config(),
        )
        handle_state(state)
    except Exception as e:
        # Clear any broken pending tool calls from checkpointer by resetting thread
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"❌ Error: {e}"
        })

def handle_state(state: dict):
    """Check if interrupted (HITL) or finished — LangGraph 1.x compatible."""
    # In LangGraph 1.x, use get_state() to check for pending tasks
    snapshot = agent.get_state(config=get_config())

    # Check if graph is paused at the tools node (HITL interrupt)
    is_interrupted = snapshot.next and "tools" in snapshot.next

    if is_interrupted:
        # Extract tool call info from the last AIMessage
        messages = snapshot.values.get("messages", [])
        tool_name = "unknown_tool"
        tool_args = {}

        for msg in reversed(messages):
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                tc = msg.tool_calls[0]
                tool_name = tc.get("name", "unknown_tool")
                tool_args = tc.get("args", {})
                break

        st.session_state.pending_state  = snapshot
        st.session_state.hitl_active    = True
        st.session_state.hitl_tool      = tool_name
        st.session_state.hitl_args      = tool_args
        st.session_state.hitl_edit_val  = list(tool_args.values())[0] \
                                          if tool_args else ""
    else:
        # Agent finished — extract final answer
        final = state["messages"][-1]
        answer = final.content if hasattr(final, "content") else str(final)
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.total_queries += 1
        st.session_state.hitl_active   = False
        st.session_state.pending_state = None

def resume_agent(command: Command):
    try:
        state = agent.invoke(command, config=get_config())
        handle_state(state)
    except Exception as e:
        # Reset thread so broken history doesn't persist
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"❌ Error resuming: {e}"
        })
        st.session_state.hitl_active = False


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Research Agent Pro")

    turns_used = st.session_state.total_queries
    remaining  = MAX_TURNS - turns_used

    st.markdown(f"""
    <div class="stat-card">
        <div class="stat-val">{turns_used}</div>
        <div class="stat-lbl">Turns used</div>
    </div>
    <div class="stat-card">
        <div class="stat-val">{remaining}</div>
        <div class="stat-lbl">Turns remaining</div>
    </div>
    <div class="stat-card">
        <div class="stat-val">{len(st.session_state.audit_log)}</div>
        <div class="stat-lbl">HITL decisions made</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📡 Model")
    st.info(f"**{MODEL_NAME}** · temp {TEMPERATURE}")

    st.markdown("---")
    st.markdown("### 🎮 Actions")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear", use_container_width=True):
            for k, v in defaults.items():
                st.session_state[k] = v if not callable(v) else v()
            st.session_state.thread_id  = str(uuid.uuid4())
            st.session_state.start_time = datetime.now()
            st.rerun()
    with col2:
        if st.session_state.messages:
            export = "\n\n".join(
                f"{'User' if m['role']=='user' else 'Agent'}: {m['content']}"
                for m in st.session_state.messages
            )
            st.download_button(
                "💾 Export", data=export,
                file_name=f"research_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain", use_container_width=True,
            )

    # HITL audit log
    if st.session_state.audit_log:
        st.markdown("---")
        st.markdown("### 📋 Audit Log")
        for entry in reversed(st.session_state.audit_log[-10:]):
            icon = "✅" if entry["decision"] == "approve" \
                   else ("✏️" if entry["decision"] == "edit" else "🚫")
            st.markdown(
                f"<div class='log-entry'>{entry['time']} {icon} "
                f"<b>{entry['tool']}</b> — {entry['decision']}</div>",
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.caption(f"Session started {st.session_state.start_time.strftime('%H:%M:%S')}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown('<h1 class="main-title">🔬 Research Agent Pro</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Human-in-the-Loop · DuckDuckGo · Wikipedia · Arxiv</p>',
    unsafe_allow_html=True,
)

# Welcome
if not st.session_state.messages and not st.session_state.hitl_active:
    st.info(
        "👋 **Welcome!** Ask any research question. "
        "Before each tool call, you'll be shown the tool parameters and asked "
        "to **Approve**, **Edit**, or **Reject** — giving you full control."
    )

# Chat history
for msg in st.session_state.messages:
    avatar = "👤" if msg["role"] == "user" else "🔬"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ── HITL decision widget ──────────────────────────────────────────────────────
if st.session_state.hitl_active:
    tool_name = st.session_state.hitl_tool
    tool_args = st.session_state.hitl_args
    icon, label = TOOL_LABELS.get(tool_name, ("🔧", tool_name))

    st.markdown(f"""
    <div class="hitl-banner">
        <div class="hitl-title">⏸ HITL Interrupt — Awaiting Your Decision</div>
        <div class="hitl-tool">{icon}  {label}</div>
        <div class="hitl-args">{json.dumps(tool_args, indent=2)}</div>
        <div style="color:#8b949e; font-size:0.85em;">
            Review the tool call above, then choose an action below.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Edit field (pre-populated with current query)
    edit_val = st.text_input(
        "✏️ Edit query before approving (optional):",
        value=st.session_state.hitl_edit_val,
        key="hitl_edit_input",
        placeholder="Leave unchanged to approve as-is",
    )

    col_a, col_e, col_r = st.columns(3)

    with col_a:
        if st.button("✅ Approve", use_container_width=True, type="primary"):
            log_action("tool_call", tool_name, "approve")
            resume_agent(Command(resume=None))
            st.rerun()

    with col_e:
        if st.button("✏️ Edit & Run", use_container_width=True):
            # Build new_args with edited value
            new_args = dict(tool_args)
            for k in new_args:
                if isinstance(new_args[k], str):
                    new_args[k] = edit_val
                    break
            log_action("tool_call", tool_name, "edit")
            resume_agent(Command(resume={"args": new_args}))
            st.rerun()

    with col_r:
        if st.button("🚫 Reject", use_container_width=True):
            log_action("tool_call", tool_name, "reject")
            resume_agent(Command(resume={"error": "Rejected by user"}))
            st.rerun()

    st.stop()   # don't show chat input while HITL banner is active

# ── Chat input ────────────────────────────────────────────────────────────────
if st.session_state.total_queries >= MAX_TURNS:
    st.warning(f"⚠️ Max turns ({MAX_TURNS}) reached. Click **Clear** in the sidebar.")
else:
    user_input = st.chat_input("🔎 Ask a research question…")
    if user_input:
        if user_input.strip().lower() == "/clear":
            for k, v in defaults.items():
                st.session_state[k] = v
            st.session_state.thread_id  = str(uuid.uuid4())
            st.session_state.start_time = datetime.now()
            st.rerun()

        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.spinner("🤔 Agent is reasoning…"):
            do_first_invoke(user_input)

        st.rerun()

# Footer
st.markdown("---")
st.markdown(
    f"<div style='text-align:center;color:#484f58;font-size:0.8em;'>"
    f"Research Agent Pro · LangGraph + Ollama · "
    f"Session: {st.session_state.start_time.strftime('%Y-%m-%d %H:%M')}"
    f"</div>",
    unsafe_allow_html=True,
)