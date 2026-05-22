"""
hitl_simple.py — Human-in-the-Loop Demo (Pure Python, no external dependencies)

SCENARIO: Customer Support Ticket Triage
-----------------------------------------
An AI automatically classifies support tickets by category and priority.
When confidence is low OR the ticket is high-stakes, the workflow PAUSES
and asks a human to review before routing the ticket.

HITL Pattern:
  AI classifies → confidence gate → (high confidence) → auto-route
                                  → (low confidence)  → human review → route

Run:
  python hitl_simple.py
"""

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ── Colours (no external deps) ───────────────────────────────────────────────
class C:
    RESET  = "\033[0m"
    BOLD   = "\033[1m"
    RED    = "\033[91m"
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    DIM    = "\033[2m"

def bold(s):  return f"{C.BOLD}{s}{C.RESET}"
def green(s): return f"{C.GREEN}{s}{C.RESET}"
def yellow(s):return f"{C.YELLOW}{s}{C.RESET}"
def red(s):   return f"{C.RED}{s}{C.RESET}"
def cyan(s):  return f"{C.CYAN}{s}{C.RESET}"
def dim(s):   return f"{C.DIM}{s}{C.RESET}"


# ── Domain Models ─────────────────────────────────────────────────────────────
class Priority(Enum):
    LOW      = "low"
    MEDIUM   = "medium"
    HIGH     = "high"
    CRITICAL = "critical"

class Category(Enum):
    BILLING    = "billing"
    TECHNICAL  = "technical"
    REFUND     = "refund"
    GENERAL    = "general"
    ESCALATION = "escalation"

@dataclass
class Ticket:
    id:             str
    customer:       str
    message:        str
    # AI outputs
    ai_category:    Optional[Category]  = None
    ai_priority:    Optional[Priority]  = None
    ai_confidence:  float               = 0.0
    ai_reasoning:   str                 = ""
    # Final (human-confirmed or auto-approved) outputs
    final_category: Optional[Category] = None
    final_priority: Optional[Priority] = None
    action_taken:   str                 = ""
    human_reviewed: bool                = False


# ── Mock AI Classifier ────────────────────────────────────────────────────────
class MockAIClassifier:
    """
    Simulates an AI classification model.
    In a real system this would call an ML model or LLM.
    Returns category, priority, and a confidence score (0–1).
    """

    _RULES = [
        # (keywords,             category,            priority,         confidence)
        (["refund","money back","charged twice","overcharged"],
                                 Category.REFUND,      Priority.HIGH,     0.65),  # always needs review
        (["billing","invoice","payment","subscription"],
                                 Category.BILLING,     Priority.HIGH,     0.87),
        (["bug","error","crash","not working","broken","500"],
                                 Category.TECHNICAL,   Priority.HIGH,     0.83),
        (["slow","performance","lag","timeout"],
                                 Category.TECHNICAL,   Priority.MEDIUM,   0.78),
        (["urgent","emergency","asap","critical","down"],
                                 Category.ESCALATION,  Priority.CRITICAL, 0.60),  # ambiguous → review
        (["cancel","delete my account","unsubscribe"],
                                 Category.BILLING,     Priority.MEDIUM,   0.72),
        (["how to","help","question","confused"],
                                 Category.GENERAL,     Priority.LOW,      0.91),
        (["feature","request","suggestion","idea"],
                                 Category.GENERAL,     Priority.LOW,      0.88),
    ]

    def classify(self, ticket: Ticket) -> Ticket:
        print(dim(f"   [AI] Analysing ticket {ticket.id}..."))
        time.sleep(0.4)

        msg = ticket.message.lower()
        for keywords, category, priority, confidence in self._RULES:
            if any(k in msg for k in keywords):
                ticket.ai_category   = category
                ticket.ai_priority   = priority
                ticket.ai_confidence = confidence
                ticket.ai_reasoning  = f"Matched keywords: {[k for k in keywords if k in msg]}"
                return ticket

        # Default fallback — low confidence
        ticket.ai_category   = Category.GENERAL
        ticket.ai_priority   = Priority.LOW
        ticket.ai_confidence = 0.55
        ticket.ai_reasoning  = "No strong keyword match — uncertain classification"
        return ticket


# ── HITL Workflow ─────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.75  # Below this → human review

CATEGORY_LABELS = {c.value: c for c in Category}
PRIORITY_LABELS = {p.value: p for p in Priority}


class SupportWorkflow:
    """
    Core HITL workflow.

    Pipeline:
      1. AI classifies the ticket
      2. Confidence gate decides: auto-route OR pause for human
      3. Human reviews, then approves / overrides / escalates
      4. Ticket is routed with a final decision
    """

    def __init__(self):
        self.processed:          list[Ticket] = []
        self.auto_count:         int = 0
        self.human_review_count: int = 0

    # ── Step 1: AI ─────────────────────────────────────────────────────────
    def _ai_classify(self, ticket: Ticket) -> Ticket:
        classifier = MockAIClassifier()
        return classifier.classify(ticket)

    # ── Step 2: Gate ────────────────────────────────────────────────────────
    def _needs_human_review(self, ticket: Ticket) -> tuple[bool, str]:
        """Return (needs_review, reason)"""
        if ticket.ai_confidence < CONFIDENCE_THRESHOLD:
            return True, f"Low confidence ({ticket.ai_confidence:.0%} < {CONFIDENCE_THRESHOLD:.0%})"
        if ticket.ai_priority == Priority.CRITICAL:
            return True, "Critical priority — always requires human sign-off"
        if ticket.ai_category == Category.REFUND:
            return True, "Refund requests require human approval (policy)"
        return False, ""

    # ── Step 3a: Auto-route ─────────────────────────────────────────────────
    def _auto_process(self, ticket: Ticket) -> Ticket:
        ticket.final_category = ticket.ai_category
        ticket.final_priority = ticket.ai_priority
        ticket.action_taken   = f"Auto-routed by AI (confidence {ticket.ai_confidence:.0%})"
        self.auto_count += 1
        print(green(f"   ✔ Auto-routed  [{ticket.final_priority.value.upper()}] → {ticket.final_category.value}"))
        return ticket

    # ── Step 3b: Human review (the HITL interrupt) ──────────────────────────
    def _human_review(self, ticket: Ticket, reason: str) -> Ticket:
        """
        *** THIS IS THE HITL CHECKPOINT ***
        Execution pauses here and waits for human input.
        """
        print()
        print(bold(yellow("  ╔══════════════════════════════════════════════════╗")))
        print(bold(yellow("  ║         🛑  HUMAN REVIEW REQUIRED               ║")))
        print(bold(yellow("  ╚══════════════════════════════════════════════════╝")))
        print(f"  Ticket ID : {bold(ticket.id)}")
        print(f"  Customer  : {ticket.customer}")
        print(f"  Message   : {cyan(ticket.message)}")
        print()
        print(f"  AI Suggestion:")
        print(f"    Category   : {ticket.ai_category.value}")
        print(f"    Priority   : {ticket.ai_priority.value}")
        print(f"    Confidence : {ticket.ai_confidence:.0%}")
        print(f"    Reasoning  : {dim(ticket.ai_reasoning)}")
        print()
        print(red(f"  Why review? {reason}"))
        print()
        print("  What would you like to do?")
        print("    [1] Approve AI suggestion")
        print("    [2] Override category / priority")
        print("    [3] Escalate to senior agent")
        print("    [4] Reject / close ticket")
        print()

        while True:
            choice = input("  Your choice (1-4): ").strip()
            if choice in ("1", "2", "3", "4"):
                break
            print(red("  Invalid choice. Enter 1, 2, 3, or 4."))

        if choice == "1":
            ticket.final_category = ticket.ai_category
            ticket.final_priority = ticket.ai_priority
            ticket.action_taken   = "Human approved AI suggestion"

        elif choice == "2":
            cats = " | ".join(CATEGORY_LABELS.keys())
            pris = " | ".join(PRIORITY_LABELS.keys())
            print(f"\n  Categories : {cyan(cats)}")
            cat_input = input("  Enter category: ").strip().lower()
            ticket.final_category = CATEGORY_LABELS.get(cat_input, ticket.ai_category)

            print(f"  Priorities : {cyan(pris)}")
            pri_input = input("  Enter priority: ").strip().lower()
            ticket.final_priority = PRIORITY_LABELS.get(pri_input, ticket.ai_priority)

            ticket.action_taken = (
                f"Human override → {ticket.final_category.value} / {ticket.final_priority.value}"
            )

        elif choice == "3":
            ticket.final_category = Category.ESCALATION
            ticket.final_priority = Priority.CRITICAL
            ticket.action_taken   = "Escalated to senior agent by human"

        else:  # 4
            ticket.final_category = ticket.ai_category
            ticket.final_priority = Priority.LOW
            ticket.action_taken   = "Ticket closed/rejected by human"

        ticket.human_reviewed = True
        self.human_review_count += 1
        print(green(f"\n  ✔ Decision saved: {ticket.action_taken}"))
        return ticket

    # ── Main entry point ────────────────────────────────────────────────────
    def process(self, ticket: Ticket) -> Ticket:
        print(f"\n{bold('─'*55)}")
        print(f"📋 Ticket {bold(ticket.id)}  |  {dim(ticket.customer)}")
        print(f"   \"{ticket.message}\"")

        # 1. AI classifies
        ticket = self._ai_classify(ticket)

        # 2. Gate: should a human intervene?
        needs_review, reason = self._needs_human_review(ticket)

        # 3. Route accordingly
        if needs_review:
            ticket = self._human_review(ticket, reason)
        else:
            ticket = self._auto_process(ticket)

        self.processed.append(ticket)
        return ticket

    def print_summary(self):
        total = len(self.processed)
        print(f"\n{bold('═'*55)}")
        print(bold("  📊  WORKFLOW SUMMARY"))
        print(bold("═"*55))
        print(f"  Total tickets processed : {total}")
        print(f"  Auto-routed by AI       : {green(str(self.auto_count))} ({self.auto_count/total:.0%})")
        print(f"  Required human review   : {yellow(str(self.human_review_count))} ({self.human_review_count/total:.0%})")
        print()
        print(f"  {'ID':<12} {'PRIORITY':<12} {'CATEGORY':<14} {'BY':<6}  ACTION")
        print(f"  {'─'*12} {'─'*12} {'─'*14} {'─'*6}  {'─'*30}")
        for t in self.processed:
            who  = yellow("👤 Human") if t.human_reviewed else green("🤖 AI   ")
            pri  = t.final_priority.value.upper()
            cat  = t.final_category.value
            print(f"  {t.id:<12} {pri:<12} {cat:<14} {who}  {dim(t.action_taken)}")
        print()


# ── Sample Tickets ─────────────────────────────────────────────────────────────
SAMPLE_TICKETS = [
    Ticket("TKT-001", "Alice Brown",
           "I was charged twice for my subscription this month. Please help!"),
    Ticket("TKT-002", "Bob Smith",
           "How do I export my data from the dashboard?"),
    Ticket("TKT-003", "Carol White",
           "The app crashes every time I click the Reports tab. Error 500."),
    Ticket("TKT-004", "David Lee",
           "I need a refund for my last payment immediately."),
    Ticket("TKT-005", "Eva Martinez",
           "URGENT!! Our entire team is locked out and production is down!"),
    Ticket("TKT-006", "Frank Chen",
           "I love the product, just wanted to suggest a dark mode feature."),
]


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print(bold(cyan("\n╔══════════════════════════════════════════════════════╗")))
    print(bold(cyan("║   Human-in-the-Loop (HITL) Demo — Ticket Triage     ║")))
    print(bold(cyan("╚══════════════════════════════════════════════════════╝")))
    print(dim(f"""
  Confidence threshold: {CONFIDENCE_THRESHOLD:.0%}
  • Tickets above threshold → auto-routed by AI
  • Tickets below threshold, or critical/refund → YOU decide
"""))

    workflow = SupportWorkflow()

    for ticket in SAMPLE_TICKETS:
        workflow.process(ticket)

    workflow.print_summary()


if __name__ == "__main__":
    main()
