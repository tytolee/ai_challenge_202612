from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import (
    filter_candidates,
    finalize_announcement,
    generate_response,
    human_approval,
    rank_menus,
    validate_input,
)
from .state import LunchAgentState


def route_after_validation(state: LunchAgentState) -> str:
    if state.get("is_valid_input"):
        return "filter_candidates"
    return "invalid_end"


def route_after_approval(state: LunchAgentState) -> str:
    status = state.get("approval_status")
    if status == "approved":
        return "finalize_announcement"
    if status == "rejected":
        return "filter_candidates"
    return "await_user"


def build_lunch_graph():
    workflow = StateGraph(LunchAgentState)

    workflow.add_node("validate_input", validate_input)
    workflow.add_node("filter_candidates", filter_candidates)
    workflow.add_node("rank_menus", rank_menus)
    workflow.add_node("generate_response", generate_response)
    workflow.add_node("human_approval", human_approval)
    workflow.add_node("finalize_announcement", finalize_announcement)

    workflow.add_edge(START, "validate_input")
    workflow.add_conditional_edges(
        "validate_input",
        route_after_validation,
        {
            "filter_candidates": "filter_candidates",
            "invalid_end": END,
        },
    )
    workflow.add_edge("filter_candidates", "rank_menus")
    workflow.add_edge("rank_menus", "generate_response")
    workflow.add_edge("generate_response", "human_approval")
    workflow.add_conditional_edges(
        "human_approval",
        route_after_approval,
        {
            "finalize_announcement": "finalize_announcement",
            "filter_candidates": "filter_candidates",
            "await_user": END,
        },
    )
    workflow.add_edge("finalize_announcement", END)

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)