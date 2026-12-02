"""Conversation history trimming.

Two separate cost problems live here.

**Depth.** The whole thread was re-sent to the model on every turn, so a long
conversation's input cost climbed without any ceiling. `trim_history` keeps a
recent window instead.

**Width.** Tool results are checkpointed verbatim, and some of them are large:
a case detail carries the full customer and policy objects, `show_record`
echoes the whole matched row, `get_active_policy_status` returns every field of
a policy plus its documents, and the journey's `audit_trail` is a growing list
of strings. The model reads the `message` line and ignores the payload — but
the payload is re-billed on every subsequent turn for the life of the thread.
`compact_tool_result` strips those keys before the result is stored.

Both are conservative on purpose: correctness first, savings second. Trimming
never drops the system message, never splits a tool_call from its answering
ToolMessage (Gemini rejects that), and never touches the current turn.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

# How many messages of history to carry. A turn is typically 3-4 messages
# (human, AI+tool_call, tool result, AI answer), so this is roughly the last
# 8-10 exchanges — comfortably more than any flow needs to stay coherent.
MAX_HISTORY_MESSAGES = 40

# Result keys the model never reads but which dominate the payload size.
# The human-readable `message` field is always kept; that is what the model
# actually uses to narrate the result.
_HEAVY_KEYS = {
    "record",
    "records",
    "customer",
    "customers",
    "policy",
    "policy_detail",
    "policies",
    "case",
    "cases",
    "items",
    "results",
    "rows",
    "audit_trail",
    "readiness",
    "checklist",
    "pre_underwriting_status",
    "demo_customer",
    "entries",
    "ledger",
}

# NEVER strip these. routers/chat.py builds its SSE events by re-reading the
# ToolMessage content — `quick_actions` becomes the click-through chips,
# `navigate` drives the page jump, `last_action` the toast, `assessment` the
# score panel. Dropping them here silently removes the one-click affordances
# from the UI, which is the whole point of the product.
_UI_CRITICAL_KEYS = {"quick_actions", "navigate", "last_action", "assessment"}

# Below this there is nothing worth stripping.
_COMPACT_THRESHOLD_CHARS = 600


def compact_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    """Shrink a tool result to what the model actually needs to read.

    Returns the input unchanged when it is already small, so the common case
    (a one-line confirmation) is untouched.
    """
    if not isinstance(result, dict):
        return result

    try:
        if len(json.dumps(result, default=str)) < _COMPACT_THRESHOLD_CHARS:
            return result
    except (TypeError, ValueError):
        return result

    trimmed: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in result.items():
        if key in _UI_CRITICAL_KEYS:
            trimmed[key] = value
            continue
        if key in _HEAVY_KEYS:
            # Keep the shape visible so the model knows the data existed and
            # how much of it there was — it can re-fetch if it genuinely needs
            # a field, and it stops it claiming the list was empty.
            if isinstance(value, list):
                dropped.append(f"{key}[{len(value)}]")
            elif value not in (None, {}, ""):
                dropped.append(key)
            continue
        trimmed[key] = value

    if dropped:
        trimmed["_omitted"] = (
            "Large fields omitted from history to save tokens: "
            + ", ".join(dropped)
            + ". Call the relevant tool again if you need their contents."
        )
    return trimmed


def trim_history(messages: list[BaseMessage], limit: int = MAX_HISTORY_MESSAGES) -> list[BaseMessage]:
    """Keep recent history and send only tool calls with adjacent results.

    Older checkpoints can contain unanswered calls. Repair the model input
    without changing the checkpoint or rerunning those tools.
    """
    if limit <= 0:
        return []
    window = messages[-limit:]
    history: list[BaseMessage] = []
    index = 0
    while index < len(window):
        msg = window[index]
        index += 1
        if isinstance(msg, ToolMessage):
            continue  # The matching call was outside the window or was absent.
        if not isinstance(msg, AIMessage) or not msg.tool_calls:
            history.append(msg)
            continue

        pending = {call["id"] for call in msg.tool_calls if call.get("id")}
        results = []
        while index < len(window) and isinstance(window[index], ToolMessage):
            result = window[index]
            index += 1
            if result.tool_call_id in pending:
                pending.remove(result.tool_call_id)
                results.append(result)

        answered = {result.tool_call_id for result in results}
        calls = [call for call in msg.tool_calls if call.get("id") in answered]
        if len(calls) != len(msg.tool_calls):
            content = msg.content
            if isinstance(content, list):
                content = [part for part in content if not isinstance(part, dict) or
                           part.get("type") not in {"tool_use", "tool_call", "function_call"}]
            extra = {key: value for key, value in msg.additional_kwargs.items()
                     if key not in {"tool_calls", "function_call"}}
            msg = msg.model_copy(update={"content": content, "tool_calls": calls, "additional_kwargs": extra})
        if msg.content or calls:
            history.extend([msg, *results])

    return history
