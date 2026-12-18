"""
graph.py - The LangGraph workflow for MailMind AI.

Flow:

    START -> supervisor --(conditional edge)--> draft_agent      -> END
                                            |-> summarize_agent  -> END
                                            |-> classify_agent   -> END
                                            |-> error_handler    -> END

The supervisor checks the request and decides which agent should handle it.
All nodes read from and write to one shared state (MailState).
"""

from typing import List, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import (
    MailMindError,
    classify_email,
    decide_task,
    draft_email,
    summarize_email,
)

VALID_TASKS = ("draft", "summarize", "classify")


# ---------------------------------------------------------------------------
# 1. Shared state - every node can read it and return updates to it
# ---------------------------------------------------------------------------
class MailState(TypedDict, total=False):
    task: str          # "draft", "summarize", "classify" or "auto"
    user_input: str    # instruction (draft) or pasted email (summarize/classify)
    tone: str          # only used for drafting
    result: dict       # final structured output
    error: str         # error message, if anything failed
    trace: List[str]   # names of the nodes that ran (handy for testing)


# ---------------------------------------------------------------------------
# 2. Supervisor node - understands the request and picks the task
# ---------------------------------------------------------------------------
def supervisor_node(state: MailState) -> dict:
    trace = state.get("trace", []) + ["supervisor"]
    text = (state.get("user_input") or "").strip()

    # Missing input -> go straight to the error handler
    if not text:
        return {"error": "Please enter some text first.", "trace": trace}

    task = state.get("task", "auto")

    # If the task was not specified, let Gemini figure it out
    if task not in VALID_TASKS:
        try:
            task = decide_task(text)
        except Exception as exc:
            return {"error": str(exc), "trace": trace}

    return {"task": task, "trace": trace}


# ---------------------------------------------------------------------------
# 3. Conditional routing function - returns the name of the next node
# ---------------------------------------------------------------------------
def route_after_supervisor(state: MailState) -> str:
    if state.get("error"):
        return "error_handler"
    return {
        "draft": "draft_agent",
        "summarize": "summarize_agent",
        "classify": "classify_agent",
    }.get(state.get("task", ""), "error_handler")


# ---------------------------------------------------------------------------
# 4. Agent nodes - each one runs exactly one function from agents.py
# ---------------------------------------------------------------------------
def draft_agent_node(state: MailState) -> dict:
    trace = state.get("trace", []) + ["draft_agent"]
    try:
        result = draft_email(state["user_input"], state.get("tone", "Professional"))
        return {"result": result, "trace": trace}
    except Exception as exc:
        return {"error": str(exc), "trace": trace}


def summarize_agent_node(state: MailState) -> dict:
    trace = state.get("trace", []) + ["summarize_agent"]
    try:
        return {"result": summarize_email(state["user_input"]), "trace": trace}
    except Exception as exc:
        return {"error": str(exc), "trace": trace}


def classify_agent_node(state: MailState) -> dict:
    trace = state.get("trace", []) + ["classify_agent"]
    try:
        return {"result": classify_email(state["user_input"]), "trace": trace}
    except Exception as exc:
        return {"error": str(exc), "trace": trace}


def error_handler_node(state: MailState) -> dict:
    trace = state.get("trace", []) + ["error_handler"]
    message = state.get("error") or "Something went wrong. Please try again."
    return {"error": message, "trace": trace}


# ---------------------------------------------------------------------------
# 5. Build and compile the graph
# ---------------------------------------------------------------------------
def build_graph():
    workflow = StateGraph(MailState)

    # Nodes
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("draft_agent", draft_agent_node)
    workflow.add_node("summarize_agent", summarize_agent_node)
    workflow.add_node("classify_agent", classify_agent_node)
    workflow.add_node("error_handler", error_handler_node)

    # START -> supervisor
    workflow.add_edge(START, "supervisor")

    # supervisor -> one agent (conditional routing)
    workflow.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "draft_agent": "draft_agent",
            "summarize_agent": "summarize_agent",
            "classify_agent": "classify_agent",
            "error_handler": "error_handler",
        },
    )

    # every agent -> END
    for node in ("draft_agent", "summarize_agent", "classify_agent", "error_handler"):
        workflow.add_edge(node, END)

    return workflow.compile()


_graph = None  # compiled once and reused


def run_graph(task: str, user_input: str, tone: str = "Professional") -> dict:
    """Run the workflow and return the final state."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    try:
        return _graph.invoke(
            {"task": task, "user_input": user_input, "tone": tone, "trace": []}
        )
    except MailMindError as exc:
        return {"error": str(exc), "trace": []}
    except Exception as exc:
        return {"error": f"Unexpected error: {exc}", "trace": []}


# ---------------------------------------------------------------------------
# 6. Quick test:  python graph.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("Graph structure (Mermaid):\n")
    print(build_graph().get_graph().draw_mermaid())

    tests = [
        ("draft", "Write a leave request email to my faculty because I have fever."),
        ("summarize", "Dear Students, your final project submission is scheduled for "
                      "December 25. Submit the report, source code and presentation."),
        ("classify", "Your internship interview is scheduled for tomorrow at 10 AM. "
                     "Please confirm your availability."),
        ("auto", "Write a thank-you email to my interviewer."),
        ("draft", ""),  # empty input -> should go to error_handler
    ]
    for task, text in tests:
        out = run_graph(task, text)
        print("=" * 60)
        print("Requested:", task, "| Path:", " -> ".join(out.get("trace", [])))
        print("Error :", out.get("error"))
        print("Result:", out.get("result"))
