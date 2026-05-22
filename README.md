# Human-in-the-Loop (HITL) — POC

## What is HITL?

**Human-in-the-Loop** is a design pattern where humans are kept inside an
automated or AI-driven process. Instead of full autonomy, the system pauses at
**checkpoints** and waits for a human to review, approve, correct, or reject
before continuing.

```
 ┌─────────────┐    ┌───────────────┐    ┌──────────────────┐    ┌───────────┐
 │  AI/System  │───▶│ HITL Checkpoint│───▶│  Human Decision  │───▶│ Continue  │
 │  processes  │    │  (interrupt)   │    │ approve/reject/  │    │ workflow  │
 └─────────────┘    └───────────────┘    │    edit/skip     │    └───────────┘
                                         └──────────────────┘
```

### When to use HITL

| Situation                               | Why HITL                         |
| --------------------------------------- | -------------------------------- |
| Low-confidence AI prediction            | Human corrects uncertain outputs |
| Irreversible action (delete, send, pay) | Human confirms before commit     |
| High-stakes decision (medical, legal)   | Human accountability required    |
| Edge cases / anomalies                  | Human handles what AI can't      |
| Sensitive data or content               | Human ensures compliance         |

---

## Project Structure

```
Human-in-the-loop/
├── README.md
├── requirements.txt
│
├── hitl_simple.py        ← Demo 1: Pure Python, no external deps
│                           Customer support ticket triage
│
└── hitl_langgraph.py     ← Demo 2: LangGraph agent with real HITL interrupts
                            AI email drafting agent that pauses for approval
```

---

## Demo 1 — Simple HITL (`hitl_simple.py`)

Pure Python. No API keys needed. Demonstrates:

- Automated pipeline with confidence-based routing
- Human review gate for low-confidence / high-stakes tickets
- Override, approve, or escalate decisions

```bash
python hitl_simple.py
```

---

## Demo 2 — LangGraph Agent (`hitl_langgraph.py`)

Uses [LangGraph](https://langchain-ai.github.io/langgraph/) with its built-in
`interrupt()` primitive — the _real_ HITL mechanism used in production AI agents.

Features:

- AI agent drafts emails from instructions
- Graph pauses mid-execution with `interrupt()`
- Human sees the draft and approves / edits / rejects
- Agent resumes from the exact checkpoint with human feedback
- Works in **mock mode** (no API key) or **live mode** (OpenAI)

```bash
pip install -r requirements.txt
python hitl_langgraph.py
```

Set `OPENAI_API_KEY` env variable for live LLM responses, or run as-is for
mock mode.

---

## Key Concepts Demonstrated

| Concept                          | Where                                                     |
| -------------------------------- | --------------------------------------------------------- |
| Confidence threshold gate        | `hitl_simple.py` — `needs_human_review()`                 |
| Approval workflow                | `hitl_simple.py` — `human_review()`                       |
| Graph-based agent with interrupt | `hitl_langgraph.py` — `NodeInterrupt`                     |
| State persistence across pause   | `hitl_langgraph.py` — `MemorySaver` checkpointer          |
| Resume after human feedback      | `hitl_langgraph.py` — `graph.invoke(Command(resume=...))` |
