"""Support-ticket router: LangGraph orchestrates, Jev (TypeSafe) decides.

Flow:  START -> classify (Jev) -> [refund | tech | info | human_review] -> END
Jev answers typed questions (Choice / Noul / Score) with probabilities;
plain Python owns thresholds and routing.
"""
import os
import sys
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from typesafe_sdk import Choice, Noul, Score, TypeSafeClient

CONFIDENCE_THRESHOLD = 0.6  # below this, a human looks at the ticket


class TicketState(TypedDict, total=False):
    ticket: str
    intent: str
    confidence: float
    is_urgent: float
    frustration: float
    reply: str


# ---------- Node 1: Jev classifies the ticket in ONE request ----------
def classify(state: TicketState) -> TicketState:
    with TypeSafeClient() as client:  # reads TYPESAFE_API_KEY from env
        response = client.system_one(
            state={"ticket": state["ticket"]},
            questions={
                "intent": Choice(
                    instructions="What is the customer's main request?",
                    criteria={
                        "refund": "The customer wants money returned.",
                        "technical_help": "The customer needs a bug or integration fixed.",
                        "information": "The customer is asking for information only.",
                        "other": "None of the other options clearly fits.",
                    },
                ),
                "is_urgent": Noul(
                    instructions="Does the ticket explicitly communicate time pressure?"
                ),
                "frustration": Score(
                    instructions="How frustrated does the customer appear?",
                    criteria=[
                        "Calm and neutral",
                        "Concerned but civil",
                        "Very angry or using strong language",
                    ],
                ),
            },
        )

    intent = response.answers["intent"]
    return {
        "intent": intent.choice,
        "confidence": float(getattr(intent, "confidence", 1.0)),
        "is_urgent": float(response.answers["is_urgent"].noul),
        "frustration": float(response.answers["frustration"].score),
    }


# ---------- Router: plain code, no LLM ----------
def route(state: TicketState) -> str:
    if state["confidence"] < CONFIDENCE_THRESHOLD or state["intent"] == "other":
        return "human_review"
    return {
        "refund": "refund",
        "technical_help": "tech",
        "information": "info",
    }.get(state["intent"], "human_review")


# ---------- Handler nodes ----------
def _prefix(state: TicketState) -> str:
    return "[URGENT] " if state.get("is_urgent", 0) > 0.5 else ""


def refund(state: TicketState) -> TicketState:
    return {"reply": f"{_prefix(state)}Routed to Billing: start refund workflow."}


def tech(state: TicketState) -> TicketState:
    return {"reply": f"{_prefix(state)}Routed to Engineering support queue."}


def info(state: TicketState) -> TicketState:
    return {"reply": f"{_prefix(state)}Auto-reply with FAQ / docs links."}


def human_review(state: TicketState) -> TicketState:
    return {"reply": f"{_prefix(state)}Low confidence or unclear: sent to a human agent."}


# ---------- Build the graph ----------
def build_graph():
    g = StateGraph(TicketState)
    g.add_node("classify", classify)
    g.add_node("refund", refund)
    g.add_node("tech", tech)
    g.add_node("info", info)
    g.add_node("human_review", human_review)

    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        route,
        {"refund": "refund", "tech": "tech", "info": "info", "human_review": "human_review"},
    )
    for node in ("refund", "tech", "info", "human_review"):
        g.add_edge(node, END)
    return g.compile()


if __name__ == "__main__":
    if not os.getenv("TYPESAFE_API_KEY"):
        sys.exit("Set TYPESAFE_API_KEY first (https://console.typesafe.ai/settings/keys)")

    ticket = " ".join(sys.argv[1:]) or "I was charged twice and need the duplicate refunded today."
    result = build_graph().invoke({"ticket": ticket})

    print(f"Ticket     : {ticket}")
    print(f"Intent     : {result['intent']} (confidence {result['confidence']:.2f})")
    print(f"Urgent     : {result['is_urgent']:.2f}")
    print(f"Frustration: {result['frustration']:.2f}")
    print(f"Action     : {result['reply']}")
