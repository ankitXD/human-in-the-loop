"""
hitl_langgraph.py — Human-in-the-Loop with LangGraph
======================================================

SCENARIO: AI Email Drafting Agent
-----------------------------------
An AI agent helps a user compose professional emails.
Before sending, it PAUSES (interrupt) and asks the human to:
  • Approve and send
  • Edit the draft
  • Reject and start over

This demonstrates LangGraph's built-in HITL primitives:
  • interrupt()      — suspends graph execution mid-node
  • MemorySaver      — persists graph state across the pause
  • Command(resume=) — resumes from the exact checkpoint with human input

Architecture:
  ┌──────────┐    ┌──────────────┐    ┌─────────────────────┐    ┌────────┐
  │  draft   │───▶│   review     │───▶│  human_decision     │───▶│ send   │
  │  (AI)    │    │  (interrupt) │    │  approve/edit/reject│    │ / end  │
  └──────────┘    └──────────────┘    └─────────────────────┘    └────────┘

Run (mock mode — no API key needed):
  python hitl_langgraph.py

Run (live LLM mode):
  set OPENAI_API_KEY=sk-...
  python hitl_langgraph.py

Install dependencies first:
  pip install -r requirements.txt
"""

import os
from typing import Annotated, TypedDict

# ── LangGraph imports ─────────────────────────────────────────────────────────
try:
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command, interrupt
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False

# ── Optional: OpenAI LLM ──────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
USE_LIVE_LLM   = bool(OPENAI_API_KEY)

if USE_LIVE_LLM:
    try:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    except ImportError:
        USE_LIVE_LLM = False

# ── Colours ───────────────────────────────────────────────────────────────────
class C:
    RESET  = "\033[0m"; BOLD = "\033[1m"; DIM = "\033[2m"
    RED    = "\033[91m"; GREEN = "\033[92m"; YELLOW = "\033[93m"
    BLUE   = "\033[94m"; CYAN  = "\033[96m"

def bold(s):   return f"{C.BOLD}{s}{C.RESET}"
def green(s):  return f"{C.GREEN}{s}{C.RESET}"
def yellow(s): return f"{C.YELLOW}{s}{C.RESET}"
def red(s):    return f"{C.RED}{s}{C.RESET}"
def cyan(s):   return f"{C.CYAN}{s}{C.RESET}"
def dim(s):    return f"{C.DIM}{s}{C.RESET}"


# ── Graph State ───────────────────────────────────────────────────────────────
class EmailState(TypedDict):
    # Inputs
    instructions: str          # User's instructions for the email
    recipient:    str          # Who the email is addressed to
    # Agent outputs
    subject:      str          # Generated email subject
    body:         str          # Generated email body
    # Human feedback
    human_action: str          # "approve" | "edit" | "reject"
    human_edits:  str          # Human's edits (if action == "edit")
    # Tracking
    draft_count:  int          # Number of drafts generated
    final_sent:   bool         # Whether the email was sent


# ── Mock LLM (used when no API key is set) ────────────────────────────────────
def mock_generate_email(instructions: str, recipient: str, previous_draft: str = "") -> tuple[str, str]:
    """Generates a canned draft email for demonstration purposes."""
    if "follow up" in instructions.lower():
        subject = f"Following Up — {recipient}"
        body = (
            f"Dear {recipient},\n\n"
            "I hope this message finds you well. I wanted to follow up on our recent "
            "conversation and check whether you have had a chance to review the proposal "
            "I sent over.\n\n"
            "Please let me know if you have any questions or would like to schedule a call "
            "to discuss further. I am happy to work around your schedule.\n\n"
            "Looking forward to hearing from you.\n\n"
            "Best regards"
        )
    elif "apology" in instructions.lower() or "sorry" in instructions.lower():
        subject = f"Sincere Apologies — {recipient}"
        body = (
            f"Dear {recipient},\n\n"
            "I am writing to sincerely apologise for the inconvenience caused by the recent "
            "delay in delivery. We understand this has impacted your planning and we take "
            "full responsibility.\n\n"
            "We have since resolved the underlying issue and have put measures in place to "
            "ensure this does not happen again. As a gesture of goodwill, we would like to "
            "offer you a 20% discount on your next order.\n\n"
            "Thank you for your patience and understanding.\n\n"
            "Sincerely"
        )
    elif "meeting" in instructions.lower() or "schedule" in instructions.lower():
        subject = f"Meeting Request — {recipient}"
        body = (
            f"Dear {recipient},\n\n"
            "I hope you are doing well. I would like to request a brief meeting at your "
            "earliest convenience to discuss the upcoming project milestones.\n\n"
            "Please let me know your availability for a 30-minute call this week or next. "
            "I am flexible with timing and happy to accommodate your schedule.\n\n"
            "Thank you and I look forward to connecting.\n\n"
            "Warm regards"
        )
    else:
        subject = f"Important Update — {recipient}"
        body = (
            f"Dear {recipient},\n\n"
            "I hope this email finds you well. I wanted to reach out regarding your recent "
            f"enquiry: '{instructions[:60]}...' \n\n"
            "We have reviewed the matter carefully and I am pleased to provide the "
            "following update. Our team is actively working on this and you can expect "
            "a full resolution within 2 business days.\n\n"
            "Please do not hesitate to get in touch should you require any further "
            "information in the meantime.\n\n"
            "Kind regards"
        )
    return subject, body


def live_generate_email(instructions: str, recipient: str, previous_draft: str = "") -> tuple[str, str]:
    """Calls the OpenAI LLM to generate a draft email."""
    context = ""
    if previous_draft:
        context = f"\n\nPrevious draft that was rejected:\n{previous_draft}\nPlease generate a different approach."

    prompt = (
        f"You are a professional email writer. Draft a concise, formal email.\n\n"
        f"Recipient: {recipient}\n"
        f"Instructions: {instructions}{context}\n\n"
        f"Respond with exactly two lines:\n"
        f"SUBJECT: <subject line>\n"
        f"BODY:\n<email body>"
    )
    response = llm.invoke(prompt)
    text = response.content
    lines = text.strip().splitlines()
    subject = ""
    body_lines = []
    in_body = False
    for line in lines:
        if line.startswith("SUBJECT:"):
            subject = line.replace("SUBJECT:", "").strip()
        elif line.startswith("BODY:"):
            in_body = True
        elif in_body:
            body_lines.append(line)
    body = "\n".join(body_lines).strip()
    return subject or "Draft Email", body or text


# ── Graph Nodes ───────────────────────────────────────────────────────────────

def draft_email(state: EmailState) -> EmailState:
    """Node 1: AI drafts the email."""
    print(f"\n{dim('─'*55)}")
    print(bold("  🤖  AI: Generating email draft..."))

    previous = state.get("body", "")
    instructions = state["instructions"]
    recipient    = state["recipient"]

    if USE_LIVE_LLM:
        subject, body = live_generate_email(instructions, recipient, previous)
        print(dim("  (using live OpenAI GPT-4o-mini)"))
    else:
        subject, body = mock_generate_email(instructions, recipient, previous)
        print(dim("  (using mock LLM — set OPENAI_API_KEY for live responses)"))

    count = state.get("draft_count", 0) + 1
    print(green(f"  ✔ Draft #{count} generated"))

    return {**state, "subject": subject, "body": body, "draft_count": count}


def review_email(state: EmailState) -> EmailState:
    """
    Node 2: HITL CHECKPOINT — execution is SUSPENDED here.

    LangGraph's interrupt() serialises the entire graph state to the
    checkpointer (MemorySaver) and raises a special exception that
    bubbles up to the caller.  The caller sees InvokeInterrupt.

    When the human calls graph.invoke(Command(resume=<feedback>), ...),
    LangGraph restores the state, replays up to this node, and the
    interrupt() call returns the human's feedback value.
    """
    print(f"\n{bold(yellow('  ╔══════════════════════════════════════════════════╗'))}")
    print(bold(yellow("  ║     🛑  HUMAN REVIEW — Email Draft Ready          ║")))
    print(bold(yellow("  ╚══════════════════════════════════════════════════╝")))
    print(f"\n  To : {cyan(state['recipient'])}")
    print(f"  Sub: {bold(state['subject'])}")
    print()
    print("  " + "\n  ".join(state["body"].splitlines()))
    print()
    print("  " + dim(f"(Draft #{state.get('draft_count', 1)})"))
    print()
    print("  Options:")
    print("    [1] Approve & send")
    print("    [2] Edit draft manually")
    print("    [3] Reject — regenerate entirely")
    print()

    # *** THE HITL INTERRUPT ***
    # Execution pauses here. The graph state is checkpointed.
    # This function won't return until the human resumes the graph.
    human_response = interrupt("Please review the email draft above.")

    # We arrive here only AFTER the human has called graph.invoke(Command(resume=...))
    return {**state, **human_response}


def route_after_review(state: EmailState) -> str:
    """Conditional edge: where to go based on human decision."""
    action = state.get("human_action", "")
    if action == "approve":
        return "send_email"
    elif action == "edit":
        return "apply_edits"
    else:  # reject → regenerate
        return "draft_email"


def apply_edits(state: EmailState) -> EmailState:
    """Node 3a: Applies human's manual edits to the draft."""
    edits = state.get("human_edits", "")
    # In a real system you might call the LLM to incorporate edits intelligently.
    # Here we simply append the edited text as the new body.
    print(bold("\n  ✏️  Applying your edits..."))
    return {**state, "body": edits}


def send_email(state: EmailState) -> EmailState:
    """Node 4: 'Sends' the email (simulated)."""
    print(f"\n{bold(green('  ╔══════════════════════════════════════════════════╗'))}")
    print(bold(green("  ║     ✉️   EMAIL SENT SUCCESSFULLY                  ║")))
    print(bold(green("  ╚══════════════════════════════════════════════════╝")))
    print(f"\n  To      : {cyan(state['recipient'])}")
    print(f"  Subject : {bold(state['subject'])}")
    print(f"  Drafts  : {state.get('draft_count', 1)}")
    print()
    return {**state, "final_sent": True}


# ── Build the Graph ────────────────────────────────────────────────────────────
def build_graph():
    builder = StateGraph(EmailState)

    builder.add_node("draft_email",  draft_email)
    builder.add_node("review_email", review_email)
    builder.add_node("apply_edits",  apply_edits)
    builder.add_node("send_email",   send_email)

    builder.add_edge(START,         "draft_email")
    builder.add_edge("draft_email", "review_email")

    # After human review, route based on their decision
    builder.add_conditional_edges("review_email", route_after_review, {
        "send_email":  "send_email",
        "apply_edits": "apply_edits",
        "draft_email": "draft_email",   # loop back for regeneration
    })

    builder.add_edge("apply_edits", "send_email")
    builder.add_edge("send_email",  END)

    # MemorySaver checkpointer persists state so interrupt/resume works
    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# ── Interactive HITL Loop ─────────────────────────────────────────────────────
def run_interactive(graph, config: dict, initial_state: EmailState):
    """
    Drives the graph through the HITL loop.

    Pattern:
      1. graph.invoke(initial_state) → runs until interrupt()
      2. Get human input
      3. graph.invoke(Command(resume={...})) → resumes from checkpoint
      4. Repeat until graph reaches END
    """
    # Kick off the graph
    result = graph.invoke(initial_state, config)

    # Keep looping while the graph is interrupted waiting for human input
    while result.get("final_sent") is not True:
        # Collect human decision
        print("  " + bold("Your decision:"))

        while True:
            choice = input("  (1=Approve / 2=Edit / 3=Reject): ").strip()
            if choice in ("1", "2", "3"):
                break
            print(red("  Please enter 1, 2, or 3."))

        if choice == "1":
            human_feedback = {"human_action": "approve", "human_edits": ""}

        elif choice == "2":
            print()
            print("  Paste your edited email body below.")
            print("  When done, enter a line with just END")
            lines = []
            while True:
                line = input()
                if line.strip() == "END":
                    break
                lines.append(line)
            edited_body = "\n".join(lines)
            human_feedback = {"human_action": "edit", "human_edits": edited_body}

        else:  # 3 — reject
            print(yellow("  ↺ Regenerating email from scratch..."))
            human_feedback = {"human_action": "reject", "human_edits": ""}

        # Resume the graph with the human's feedback
        result = graph.invoke(Command(resume=human_feedback), config)

    print(dim("\n  Graph execution complete."))
    return result


# ── Fallback: demo without LangGraph installed ────────────────────────────────
def run_without_langgraph():
    """Minimal demo of the same HITL concept without the LangGraph dependency."""
    print(yellow("\n  ⚠  langgraph not installed. Running simplified demo.\n"))
    print(dim("  Install with:  pip install -r requirements.txt\n"))

    recipient    = input("  Recipient name : ").strip() or "Mr. Johnson"
    instructions = input("  Instructions   : ").strip() or "follow up on the proposal I sent last week"

    draft_count = 0
    subject, body = "", ""

    while True:
        subject, body = mock_generate_email(instructions, recipient, body)
        draft_count += 1

        print(f"\n{bold(yellow('  ─── Draft #{draft} ───'.replace('#draft', f'#{draft_count}')))} ")
        print(f"  To : {cyan(recipient)}")
        print(f"  Sub: {bold(subject)}")
        print()
        print("  " + "\n  ".join(body.splitlines()))
        print()
        print("  [1] Approve & send  [2] Edit  [3] Reject & redo")

        while True:
            choice = input("  Choice: ").strip()
            if choice in ("1", "2", "3"):
                break

        if choice == "1":
            print(green(f"\n  ✉️  Email to '{recipient}' sent! (Draft #{draft_count})"))
            break
        elif choice == "2":
            print("  Paste edited body (END to finish):")
            lines = []
            while True:
                line = input()
                if line.strip() == "END":
                    break
                lines.append(line)
            body = "\n".join(lines)
            print(green("\n  ✉️  Edited email sent!"))
            break
        else:
            print(yellow("  ↺ Regenerating..."))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(bold(cyan("\n╔══════════════════════════════════════════════════════╗")))
    print(bold(cyan("║   Human-in-the-Loop (HITL) — LangGraph Agent Demo   ║")))
    print(bold(cyan("╚══════════════════════════════════════════════════════╝")))
    mode = "🟢 LIVE (OpenAI)" if USE_LIVE_LLM else "🟡 MOCK (no API key)"
    print(dim(f"  LLM mode: {mode}"))

    if not LANGGRAPH_AVAILABLE:
        run_without_langgraph()
        return

    print()
    recipient    = input("  Recipient name    : ").strip() or "Ms. Thompson"
    instructions = input("  Email instructions: ").strip() or "follow up on the project proposal I sent last week"

    initial_state: EmailState = {
        "instructions": instructions,
        "recipient":    recipient,
        "subject":      "",
        "body":         "",
        "human_action": "",
        "human_edits":  "",
        "draft_count":  0,
        "final_sent":   False,
    }

    # Each run needs a unique thread_id so MemorySaver can store its checkpoint
    config = {"configurable": {"thread_id": "email-session-1"}}

    graph = build_graph()
    run_interactive(graph, config, initial_state)


if __name__ == "__main__":
    main()
