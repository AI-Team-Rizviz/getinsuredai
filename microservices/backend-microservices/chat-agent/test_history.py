from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from history import trim_history


def test_repair_short_history_with_an_unanswered_tool_call():
    user = HumanMessage(content="Search leads")
    calls = AIMessage(content="", tool_calls=[
        {"name": "list_leads", "args": {}, "id": "answered"},
        {"name": "list_customers", "args": {}, "id": "abandoned"},
    ])
    result = ToolMessage(content="No leads matched.", tool_call_id="answered")
    next_user = HumanMessage(content="Show recently added customers")

    repaired = trim_history([user, calls, result, next_user])

    assert repaired == [user, calls.model_copy(update={"tool_calls": calls.tool_calls[:1]}), result, next_user]
    assert len(calls.tool_calls) == 2


def test_remove_tool_results_when_the_call_is_outside_the_window():
    calls = AIMessage(content="", tool_calls=[{"name": "list_leads", "args": {}, "id": "call"}])
    result = ToolMessage(content="No leads matched.", tool_call_id="call")
    user = HumanMessage(content="Show recently added customers")

    assert trim_history([calls, result, user], limit=2) == [user]
