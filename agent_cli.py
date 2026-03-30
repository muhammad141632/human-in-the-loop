"""
agent_cli.py — Research Agent Pro (CLI)
Multi-turn conversational agent with Human-in-the-Loop (HITL) approval gates,
LangGraph interrupts, SqliteSaver checkpointing, and real-time streaming.
"""

import os
import json
from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun, ArxivQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME  = os.getenv("MODEL_NAME",    "qwen3.5:cloud")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.5"))
MAX_TURNS   = int(os.getenv("MAX_TURNS",     "10"))
DB_PATH     = os.getenv("CHECKPOINT_DB",     "checkpoints.db")

# ── LLM ───────────────────────────────────────────────────────────────────────
llm = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)

# ── Tools ─────────────────────────────────────────────────────────────────────
web_search = DuckDuckGoSearchRun()
wikipedia  = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=3))
arxiv      = ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=3))

TOOLS = [web_search, wikipedia, arxiv]

TOOL_LABELS = {
    "duckduckgo_search": "🔍  DuckDuckGo Web Search",
    "wikipedia":         "📖  Wikipedia Lookup",
    "arxiv":             "📄  Arxiv Paper Search",
}

SYSTEM_PROMPT = (
    "You are Research Agent Pro — an expert research assistant with access to "
    "web search (DuckDuckGo), Wikipedia, and Arxiv. "
    "Your job is to answer the user's research questions accurately and thoroughly. "
    "Always choose the most appropriate tool for each query: "
    "  • DuckDuckGo for current events, news, and general web queries. "
    "  • Wikipedia for encyclopedic background and factual overviews. "
    "  • Arxiv for scientific papers, academic research, and technical topics. "
    "Synthesize results across tools when needed. "
    "Be concise but complete. Cite sources when relevant."
)

# ── HITL Gate ─────────────────────────────────────────────────────────────────
def hitl_gate(tool_name: str, tool_args: dict) -> tuple[str, dict | None]:
    """
    Present the pending tool call to the human and collect a decision.
    Returns: ('approve', args) | ('edit', new_args) | ('reject', reason_dict)
    """
    label = TOOL_LABELS.get(tool_name, f"🔧  {tool_name}")
    args_display = json.dumps(tool_args, indent=4)

    print("\n" + "━" * 64)
    print("  ⏸  HITL INTERRUPT — Awaiting your approval")
    print(f"  Tool   : {label}")
    print(f"  Params :\n{args_display}")
    print("━" * 64)
    print("  Options:  [A] Approve    [E] Edit params    [R] Reject")

    while True:
        raw = input("  ➤  Decision: ").strip().lower()

        if raw in ("a", "approve", ""):
            print("  ✅ Approved — executing tool call...")
            return "approve", tool_args

        elif raw in ("e", "edit"):
            print(f"\n  Current params:\n{args_display}")
            new_val = input("  ✏️  Enter new query/value: ").strip()
            new_args = dict(tool_args)
            for k, v in new_args.items():
                if isinstance(v, str):
                    new_args[k] = new_val
                    break
            print(f"  ✏️  Updated: {json.dumps(new_args)}")
            confirm = input("  Confirm? [Y/n]: ").strip().lower()
            if confirm in ("", "y", "yes"):
                return "edit", new_args
            else:
                print("  ↩  Edit cancelled — re-entering decision...")

        elif raw in ("r", "reject"):
            reason = input("  🚫 Reason for rejection (optional): ").strip()
            print(f"  🚫 Tool call rejected.")
            return "reject", {"error": reason or "Rejected by user"}

        else:
            print("  ❌ Invalid input. Type A, E, or R.")


# ── Turn counter ──────────────────────────────────────────────────────────────
turn_count = 0

# ── Main chat loop ────────────────────────────────────────────────────────────
def run_cli():
    global turn_count

    print("\n" + "═" * 64)
    print("  🤖  Research Agent Pro — Human-in-the-Loop Edition")
    print(f"  Model: {MODEL_NAME}  |  Max turns: {MAX_TURNS}")
    print("  Commands: 'quit' · 'exit' · 'clear' · 'help'")
    print("═" * 64 + "\n")

    checkpointer = MemorySaver()
    agent = create_react_agent(
        model=llm,
        tools=TOOLS,
        prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
        interrupt_before=["tools"],
    )

    thread_id = "cli-session-001"
    config    = {"configurable": {"thread_id": thread_id}}

    while True:
        # ── Input ─────────────────────────────────────────────────────
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n👋  Goodbye!\n")
            break

        if not user_input:
            continue

        cmd = user_input.lower()

        if cmd in ("quit", "exit"):
            print("\n👋  Goodbye!\n")
            break

        if cmd == "clear":
            thread_id = f"cli-session-{os.urandom(4).hex()}"
            config    = {"configurable": {"thread_id": thread_id}}
            turn_count = 0
            print("🔄  Memory cleared — new session started.\n")
            continue

        if cmd == "help":
            print("""
  ┌─────────────────────────────────────────────────────┐
  │  Research Agent Pro — Help                          │
  │                                                     │
  │  Just type your research question and press Enter.  │
  │                                                     │
  │  HITL controls (shown at each tool call):           │
  │    A — Approve  the tool call                       │
  │    E — Edit     the tool's query before running     │
  │    R — Reject   the tool call (agent will skip it)  │
  │                                                     │
  │  Commands:                                          │
  │    clear  — Start a fresh conversation              │
  │    help   — Show this help                          │
  │    quit   — Exit the program                        │
  └─────────────────────────────────────────────────────┘
""")
            continue

        # ── Turn limit ────────────────────────────────────────────────
        if turn_count >= MAX_TURNS:
            print(
                f"⚠️  Max turns ({MAX_TURNS}) reached. "
                "Type 'clear' to start a new session.\n"
            )
            continue

        # ── First invocation ──────────────────────────────────────────
        print()
        try:
            state = agent.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config=config,
            )
        except Exception as e:
            print(f"❌  Error: {e}\n")
            continue

        # ── HITL loop ─────────────────────────────────────────────────
        # LangGraph 1.x: use get_state() to check for pending tasks
        while True:
            snapshot = agent.get_state(config=config)
            is_interrupted = snapshot.next and "tools" in snapshot.next
            if not is_interrupted:
                break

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

            decision, payload = hitl_gate(tool_name, tool_args)

            try:
                if decision == "approve":
                    state = agent.invoke(Command(resume={}), config=config)

                elif decision == "edit":
                    state = agent.invoke(
                        Command(resume={"args": payload}), config=config
                    )

                else:  # reject
                    state = agent.invoke(
                        Command(resume=payload), config=config
                    )
            except Exception as e:
                print(f"❌  Error resuming agent: {e}\n")
                break

        # ── Final answer ──────────────────────────────────────────────
        turn_count += 1
        remaining = MAX_TURNS - turn_count

        final_msg = state["messages"][-1]
        answer    = final_msg.content if hasattr(final_msg, "content") else str(final_msg)

        print("\n" + "─" * 64)
        print(f"AI: {answer}")

        if remaining <= 2:
            print(f"\n  ⚠️  Only {remaining} turn(s) remaining. Type 'clear' to reset.")
        print()


if __name__ == "__main__":
    run_cli()
