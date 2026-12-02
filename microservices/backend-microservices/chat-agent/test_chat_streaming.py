"""Conversation tokens reach SSE before the model node finishes."""
import asyncio
import json
from unittest.mock import AsyncMock, patch

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import MessagesState

from routers.chat import _consume


def payload(raw):
    return json.loads(raw.removeprefix('data: '))


def test_native_model_stream_arrives_before_node_completion():
    async def run():
        finished = False
        model = FakeListChatModel(responses=['Hello'], sleep=0.01)
        async def agent(state):
            nonlocal finished
            response = await model.ainvoke(state['messages'])
            finished = True
            return {'messages': [response]}
        builder = StateGraph(MessagesState)
        builder.add_node('agent', agent)
        builder.add_edge(START, 'agent')
        builder.add_edge('agent', END)
        events = []
        async for raw in _consume(builder.compile(), {'configurable': {'thread_id': 'test'}}, {'messages': [HumanMessage('Hi')]}):
            event = payload(raw)
            if event['type'] == 'token' and event.get('delta'):
                assert not finished
            events.append(event)
        deltas = [e for e in events if e['type'] == 'token' and e.get('delta')]
        snapshots = [e for e in events if e['type'] == 'token' and not e.get('delta')]
        assert ''.join(e['content'] for e in deltas) == 'Hello'
        assert len({e['message_id'] for e in deltas + snapshots}) == 1
        assert snapshots[0]['content'] == 'Hello'
        assert events[-1]['type'] == 'done'
    asyncio.run(run())


def test_internal_calls_stay_private_and_failed_partial_is_discarded():
    class Graph:
        async def astream(self, *args, **kwargs):
            assert kwargs['stream_mode'] == ['messages', 'updates']
            yield 'messages', (AIMessageChunk(content='private', id='internal'), {'langgraph_node': 'permission_gate'})
            yield 'messages', (AIMessageChunk(content='unfinished', id='failed'), {'langgraph_node': 'agent'})
            yield 'messages', (AIMessageChunk(content='Answer', id='ok'), {'langgraph_node': 'agent'})
            yield 'updates', {'agent': {'messages': [AIMessage(content='Answer', id='ok')]}}
            yield 'updates', {'permission_gate': {'messages': [ToolMessage(content='{"success":true,"quick_actions":[{"label":"Open Leads"}]}', tool_call_id='call', name='list_leads')]}}
    async def run():
        events = [payload(raw) async for raw in _consume(Graph(), {'configurable': {'thread_id': 'test'}}, {})]
        assert not any(e.get('content') == 'private' for e in events)
        assert {'type': 'message_discard', 'message_id': 'failed'} in events
        assert any(e['type'] == 'quick_actions' for e in events)
    asyncio.run(run())


def test_interrupt_still_pauses_the_stream():
    from types import SimpleNamespace
    class Graph:
        async def astream(self, *args, **kwargs):
            yield 'updates', {'__interrupt__': [SimpleNamespace(value={
                'kind': 'confirm', 'question': 'Proceed?',
                'tool_call': {'name': 'add_customer'},
            })]}
    async def run():
        events = [payload(raw) async for raw in _consume(Graph(), {'configurable': {'thread_id': 'test'}}, {})]
        assert events[-1]['type'] == 'interrupt'
        assert events[-1]['question'] == 'Proceed?'
        assert not any(e['type'] == 'done' for e in events)
    asyncio.run(run())


def test_reasoning_blocks_are_not_streamed_as_response_text():
    from routers.chat import _as_text
    assert _as_text([
        {'type': 'thinking', 'text': 'private'},
        {'type': 'text', 'text': 'also private', 'extras': {'thought': True}},
        {'type': 'text', 'text': 'Visible answer'},
    ]) == 'Visible answer'


def test_authorized_lead_lookup_streams_result_and_quick_actions():
    from graph import permission_gate
    from state import ChatState

    action = {"label": "Open Leads", "actionType": "navigate", "payload": "admin/leads"}
    result = {"success": True, "message": "1 lead matched.", "quick_actions": [action]}
    execute = AsyncMock(return_value=result)

    def reply_to_result(state):
        tool_reply = state["messages"][-1]
        assert isinstance(tool_reply, ToolMessage)
        return {"messages": [AIMessage(content=json.loads(tool_reply.content)["message"])]}

    builder = StateGraph(ChatState)
    builder.add_node("permission_gate", permission_gate)
    builder.add_node("agent", reply_to_result)
    builder.add_edge(START, "permission_gate")
    builder.add_edge("agent", END)
    inputs = {
        "messages": [
            HumanMessage(content="Search leads for Example"),
            AIMessage(content="", tool_calls=[{"name": "list_leads", "args": {"search": "Example"}, "id": "lookup"}]),
        ],
        "tenant_id": "test",
        "jwt_token": "test",
        "user_role": "Admin",
    }

    async def run():
        with patch("graph.execute_tool", execute):
            events = [payload(raw) async for raw in _consume(builder.compile(), {"configurable": {"thread_id": "lead-search"}}, inputs)]
        execute.assert_awaited_once()
        assert execute.call_args.args[:2] == ("list_leads", {"search": "Example"})
        assert {"type": "quick_actions", "actions": [action]} in events
        assert any(event.get("content") == result["message"] for event in events)
        assert events[-1]["type"] == "done"

    asyncio.run(run())


def test_explicit_lookups_use_fresh_results_without_a_model_call():
    from graph import build_graph

    action = {"label": "Open Leads", "actionType": "navigate", "payload": "admin/leads"}
    reply = {"success": True, "total": 2, "message": "2 lead(s) match.", "quick_actions": [action]}
    cases = (
        ("Search leads for Mahoor", "list_leads", {"search": "Mahoor"}, reply, "2 lead(s) match."),
        ("search lead for mahnoor", "list_leads", {"search": "mahnoor"}, reply, "2 lead(s) match."),
        ("How many leads?", "list_leads", {"limit": 1}, reply, "2 leads found."),
        ("Show recently added customers", "list_customers", {}, {**reply, "message": "2 customer(s)."}, "2 customer(s)."),
        ("show me the recently added customers ?", "list_customers", {}, {**reply, "message": "2 customer(s)."}, "2 customer(s)."),
        ("Count leads", "list_leads", {"limit": 1}, {"success": False, "error": "internal details"},
         "The lookup could not be completed. Please try again."),
    )

    async def run():
        for query, tool, args, result, answer in cases:
            inputs = {"messages": [HumanMessage(content=query)], "tenant_id": "test", "jwt_token": "test", "user_role": "Admin"}
            with patch("graph.providers.resolve", AsyncMock()) as model, patch("graph.execute_tool", AsyncMock(return_value=result)) as execute:
                events = [payload(raw) async for raw in _consume(build_graph(None), {"configurable": {"thread_id": "lookup"}}, inputs)]
            model.assert_not_awaited()
            execute.assert_awaited_once()
            assert execute.call_args.args[:2] == (tool, args)
            assert any(event.get("content") == answer for event in events)
            if result.get("quick_actions"):
                assert {"type": "quick_actions", "actions": [action]} in events
            assert events[-1]["type"] == "done"

    asyncio.run(run())


def test_direct_lookup_leaves_ambiguous_requests_and_role_restrictions_to_the_normal_flow():
    from graph import _direct_record_lookup

    for query in ("Find high risk customers", "Search leads for Mahoor and count all leads"):
        assert _direct_record_lookup({"messages": [HumanMessage(content=query)], "user_role": "Admin"}) is None
    assert _direct_record_lookup({"messages": [HumanMessage(content="Search leads for Mahoor")], "user_role": "Finance"}) is None


def test_model_can_interpret_a_paraphrase_and_only_skip_narration_for_a_complete_lookup():
    from graph import build_graph

    async def run():
        for query, expected, planner_calls in (
            ("What's the total on the Leads board?", "42 leads found.", 1),
            ("What's the total on the Leads board and why did it change?", "42 leads now. I need the earlier count to compare.", 2),
        ):
            call = AIMessage(content="", tool_calls=[{
                "name": "list_leads", "args": {"limit": 1, "response_mode": "count"}, "id": "model-lookup",
            }])
            model = AsyncMock()
            model.ainvoke.side_effect = [call, AIMessage(content="42 leads now. I need the earlier count to compare.")]
            tool = AsyncMock(return_value={"success": True, "total": 42, "message": "42 lead(s) match."})
            inputs = {"messages": [HumanMessage(content=query)], "tenant_id": "test", "jwt_token": "test", "user_role": "Admin"}
            with patch("graph.providers.resolve", AsyncMock()), patch("graph._llm", return_value=model), \
                    patch("graph.usage.record"), patch("graph.execute_tool", tool):
                events = [payload(raw) async for raw in _consume(build_graph(None), {"configurable": {"thread_id": "lookup"}}, inputs)]
            assert model.ainvoke.await_count == planner_calls
            tool.assert_awaited_once()
            assert tool.call_args.args[:2] == ("list_leads", {"limit": 1})
            assert any(event.get("content") == expected for event in events)
            assert events[-1]["type"] == "done"

    asyncio.run(run())
