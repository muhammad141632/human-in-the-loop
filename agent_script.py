"""
agent_script.py — Quick demo: Research Agent Pro with Human-in-the-Loop (HITL)
Runs a single query end-to-end, pausing at every tool call for human approval.
"""

import os
from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun, ArxivQueryRun
from langchain_community.utilities import WikipediaAPIWrapper, ArxivAPIWrapper
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command
from langchain_core.messages import HumanMessage

load_dotenv()

MODEL_NAME   = os.getenv("MODEL_NAME", "qwen2.5-coder:3b")
TEMPERATURE  = float(os.getenv("TEMPERATURE", "0.5"))
DB_PATH      = os.getenv("CHECKPOINT_DB", "checkpoints.db")

# ── LLM ──────────────────────────────────────────────────────────────────────
llm = ChatOllama(model=MODEL_NAME, temperature=TEMPERATURE)

# ── Tools ────────────────────────────────────────────────────────────────────
def get_weather(city: str) -> str:
    """Get current weather for a given city."""
    return f"It's always sunny in {city}!"

web_search = DuckDuckGoSearchRun()
wikipedia  = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2))
arxiv      = ArxivQueryRun(api_wrapper=ArxivAPIWrapper(top_k_results=2))

TOOLS = [get_weather, web_search, wikipedia, arxiv]

TOOL_DESCRIPTIONS = {
    "get_weather":        "🌤  Weather lookup",
    "duckduckgo_search":  "🔍  DuckDuckGo web search",
    "wikipedia":          "📖  Wikipedia article lookup",
    "arxiv":              "📄  Arxiv paper search",
}

# ── HITL helper ───────────────────────────────────────────────────────────────
def hitl_review(tool_name: str, tool_input: dict) -> tuple[str, dict | None]:
    """
    Pause execution and ask the human: approve / edit / reject.
    Returns ('approve', args) | ('edit', new_args) | ('reject', None)
    """
    label = TOOL_DESCRIPTIONS.get(tool_name, f"🔧 {tool_name}")
    print("\n" + "━" * 60)
    print(f"  ⏸  HITL INTERRUPT — tool call pending approval")
    print(f"  Tool   : {label}  ({tool_name})")
    print(f"  Params : {tool_input}")
    print("━" * 60)
    print("  [A] Approve   [E] Edit params   [R] Reject")

    while True:
        choice = input("  Your decision: ").strip().lower()
        if choice in ("a", "approve", ""):
            return "approve", tool_input
        elif choice in ("e", "edit"):
            print(f"  Current params: {tool_input}")
            new_val = input("  Enter new query/value: ").strip()
            # Update the first string-valued key (covers most tools)
            new_args = dict(tool_input)
            for k, v in new_args.items():
                if isinstance(v, str):
                    new_args[k] = new_val
                    break
            print(f"  ✏️  Updated params: {new_args}")
            return "edit", new_args
        elif choice in ("r", "reject"):
            reason = input("  Rejection reason (optional): ").strip()
            return "reject", {"reason": reason or "Rejected by user"}
        else:
            print("  ❌ Invalid — type A, E, or R")


# ── Agent + checkpointer ──────────────────────────────────────────────────────
def run_demo():
    with SqliteSaver.from_conn_string(DB_PATH) as checkpointer:
        agent = create_react_agent(
            model=llm,
            tools=TOOLS,
            checkpointer=checkpointer,
            interrupt_before=["tools"],   # ← HITL gate
        )

        config    = {"configurable": {"thread_id": "demo-thread"}}
        question  = "What is the weather in Lahore, and find a recent arxiv paper on LLM agents?"
        print(f"\n🚀 Research Agent Pro — HITL Demo")
        print(f"   Query: {question}\n")

        # ── First invocation ──────────────────────────────────────────────
        state = agent.invoke(
            {"messages": [HumanMessage(content=question)]},
            config=config,
        )

        # ── HITL loop: handle every tool-call interrupt ───────────────────
        while state.get("__interrupt__"):
            interrupt = state["__interrupt__"][0]
            tool_name  = interrupt.value["name"]
            tool_input = interrupt.value.get("args", {})

            decision, new_args = hitl_review(tool_name, tool_input)

            if decision == "approve":
                state = agent.invoke(Command(resume={}), config=config)

            elif decision == "edit":
                # Patch the tool input before resuming
                state = agent.invoke(
                    Command(resume={"args": new_args}), config=config
                )

            else:  # reject
                reason = new_args.get("reason", "Rejected by user")
                print(f"\n  🚫 Tool skipped: {reason}")
                state = agent.invoke(
                    Command(resume={"error": reason}), config=config
                )

        # ── Final answer ──────────────────────────────────────────────────
        final = state["messages"][-1].content
        print("\n" + "═" * 60)
        print("  ✅ FINAL ANSWER")
        print("═" * 60)
        print(final)
        print("═" * 60 + "\n")


if __name__ == "__main__":
    run_demo()
