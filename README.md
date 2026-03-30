# Research Agent Pro

A Human-in-the-Loop (HITL) research agent built with LangGraph, LangChain, and Ollama.

## What's new vs the original

| Feature | Before | After |
|---|---|---|
| Tool approval | Fully autonomous | Human approves every tool call |
| Edit control | None | Edit tool query before execution |
| Rejection | None | Reject any tool call with a reason |
| Checkpointing | None | SqliteSaver — survives restarts |
| Tools | DuckDuckGo only | DuckDuckGo + Wikipedia + Arxiv |
| Audit log | None | Full HITL decision history |

## HITL Execution Flow

```
User query
    → Agent reasons (ReAct loop)
    → INTERRUPT — graph pauses at tool node
    → Human reviews: tool name + params
    → [A] Approve  /  [E] Edit params  /  [R] Reject
    → Command(resume=...) restores graph from checkpoint
    → Tool executes (or skips if rejected)
    → Agent continues → final answer
```

## Setup

```bash
# Install dependencies
uv sync          # or: pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env: set MODEL_NAME to your Ollama model
```

## Run

```bash
# Streamlit UI (recommended)
streamlit run app.py

# CLI (interactive)
python agent_cli.py

# Single demo query
python agent_script.py
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `qwen3.5:cloud` | Ollama model name |
| `TEMPERATURE` | `0.5` | LLM temperature |
| `MAX_TURNS` | `10` | Max conversation turns |
| `CHECKPOINT_DB` | `checkpoints.db` | SQLite checkpoint path |

## Stack

- **Graph engine** — LangGraph + SqliteSaver
- **LLM** — Ollama (local)
- **Tools** — DuckDuckGo · Wikipedia · Arxiv
- **UI** — Streamlit / CLI
