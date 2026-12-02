"""The single consolidated tool-execution point.

Every REST call a tool makes lives here exactly once, called both by the
graph's permission_gate (graph.py) and by the non-streaming
/chat/execute-tool endpoint VoiceOverlay uses (routers/chat.py).

Handlers are registered in `_HANDLERS` rather than a single if-chain so each
tool stays independently readable and the dispatch cost stays flat as the
toolset grows.

Every handler returns a dict; three keys are special and consumed by the
frontend rather than the LLM:

  last_action   {tool_name, entity_type, entity_id, route, label}
                -> toast + navigate + highlight once a mutation lands
  quick_actions [{label, actionType, payload}]
                -> the recommendation chips under the chat input
  navigate      {route, entity_id, highlight}
                -> an explicit "go here now and pop this row" instruction,
                   used by show_record/navigate_to_page where navigating IS
                   the result rather than a side effect of a mutation
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import random
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Awaitable, Callable, Optional

import httpx

from pages import build_route, page_allowed, page_for_record, page_for_record_for, page_for_route, record_types_for, workspace_line
from langgraph.types import interrupt
from langgraph.errors import GraphInterrupt
from env_mode import is_demo, strip_demo_args
from lifecycle import application_state, approval_blockers, transition_problem, uses_specialist_reviews

TENANT_SERVICE_URL = os.environ.get("TENANT_SERVICE_URL", "http://tenant-service:8001")
API_GATEWAY_URL = os.environ.get("API_GATEWAY_URL", "http://api-gateway:8000")

DEFAULT_TENANT_ID = "00000000-0000-0000-0000-000000000001"


@dataclass
class ExecCtx:
    tenant_id: str
    jwt_token: str
    role: str = "Agent"
    # The corporate this conversation is working on (see ChatState.group_current_org_id) — decides between
    # same-named companies instead of asking.
    current_org_id: Optional[str] = None
    # web | mobile — lets a tool that runs another step re-check that step's RBAC.
    platform: str = "web"

    @property
    def headers(self) -> dict[str, str]:
        h = {"X-Tenant-Id": self.tenant_id or DEFAULT_TENANT_ID}
        if self.jwt_token:
            h["Authorization"] = f"Bearer {self.jwt_token}"
        return h

    @property
    def effective_tenant_id(self) -> str:
        return self.tenant_id or DEFAULT_TENANT_ID


@dataclass
class Ctx:
    """What each handler gets: an HTTP client already carrying this call's auth
    headers and timeout, plus the resolved tenant.

    `client` is a `_ScopedClient` (defined below) wrapping the process-wide
    pooled client — same get/post/put/patch/delete surface handlers already use.
    """
    client: Any
    tenant_id: str
    exec_ctx: ExecCtx

    def tsvc(self, path: str) -> str:
        return f"{TENANT_SERVICE_URL}/tenants/{self.tenant_id}{path}"

    def gateway(self, path: str) -> str:
        return f"{API_GATEWAY_URL}{path}"


class ChoiceNeeded(LookupError):
    """Raise instead of a plain LookupError when the candidate list that would
    resolve the lookup is already in hand — execute_tool's wrapper catches
    this specifically and attaches `quick_actions` so the user picks from
    real options instead of hitting a dead-end error string."""
    def __init__(self, message: str, quick_actions: list[dict]):
        super().__init__(message)
        self.quick_actions = quick_actions


Handler = Callable[[dict[str, Any], Ctx], Awaitable[dict[str, Any]]]
_HANDLERS: dict[str, Handler] = {}


# ── Shared HTTP client ───────────────────────────────────────────────────────
# Built once and reused, so connections stay keep-alive across the many calls a
# single turn (or a whole autonomous journey) makes.

_CLIENT: Optional[httpx.AsyncClient] = None
_CLIENT_LOCK = asyncio.Lock()


async def _shared_client() -> httpx.AsyncClient:
    global _CLIENT
    if _CLIENT is None or _CLIENT.is_closed:
        async with _CLIENT_LOCK:
            if _CLIENT is None or _CLIENT.is_closed:
                _CLIENT = httpx.AsyncClient(
                    # Connection-level retries only (safe for POSTs — nothing
                    # has been sent yet when a connect fails); response-level
                    # errors still surface normally.
                    transport=httpx.AsyncHTTPTransport(retries=2),
                    limits=httpx.Limits(max_keepalive_connections=20, max_connections=100),
                    timeout=60.0,
                )
    return _CLIENT


async def close_shared_client() -> None:
    """Called from the FastAPI lifespan on shutdown."""
    global _CLIENT
    if _CLIENT is not None and not _CLIENT.is_closed:
        await _CLIENT.aclose()
    _CLIENT = None


class _ScopedClient:
    """Thin façade over the shared client that pins this call's auth headers
    and timeout.

    Handlers already call `ctx.client.get(...)` / `.post(...)` etc. with the
    client carrying auth, so the per-call scoping has to live here rather than
    on the shared client (whose headers would otherwise leak between tenants).
    """

    __slots__ = ("_client", "_headers", "_timeout")

    def __init__(self, client: httpx.AsyncClient, headers: dict[str, str], timeout: float):
        self._client = client
        self._headers = headers
        self._timeout = timeout

    def _merge(self, kwargs: dict) -> dict:
        headers = {**self._headers, **(kwargs.pop("headers", None) or {})}
        kwargs["headers"] = headers
        kwargs.setdefault("timeout", self._timeout)
        return kwargs

    async def get(self, url: str, **kwargs):
        return await self._client.get(url, **self._merge(kwargs))

    async def post(self, url: str, **kwargs):
        return await self._client.post(url, **self._merge(kwargs))

    async def put(self, url: str, **kwargs):
        return await self._client.put(url, **self._merge(kwargs))

    async def patch(self, url: str, **kwargs):
        return await self._client.patch(url, **self._merge(kwargs))

    async def delete(self, url: str, **kwargs):
        return await self._client.delete(url, **self._merge(kwargs))


def handles(name: str):
    def register(fn: Handler) -> Handler:
        # Guard registered handlers too: group workflows may call them directly.
        from customer_availability import COMING_SOON_TOOLS, coming_soon_result
        if name in COMING_SOON_TOOLS:
            from functools import wraps
            @wraps(fn)
            async def unavailable(args, ctx):
                return coming_soon_result(name)
            fn = unavailable
        _HANDLERS[name] = fn
        return fn
    return register


# 403s that only say "wrong role" — execute_tool's generic "no access" line is right for those.
_ROLE_DENIALS = ("This action requires one of", "Commission access denied", "Tenant access denied",
                 "Commission administration requires Admin", "Account is inactive")


def relay_forbidden(fn: Handler) -> Handler:
    """execute_tool turns every 403 into "no access, ask your manager". Some 403s are
    business rules the user can act on instead — "a different administrator must
    approve", "above PKR 500,000 needs a claims manager — use Refer" — so relay those."""
    @functools.wraps(fn)
    async def wrapper(args: dict[str, Any], ctx: Ctx) -> dict[str, Any]:
        try:
            return await fn(args, ctx)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 403:
                raise
            try:
                detail = exc.response.json().get("detail")
            except ValueError:
                detail = None
            if not isinstance(detail, str) or detail.startswith(_ROLE_DENIALS):
                raise
            return {"success": False, "error": detail, "error_code": "forbidden", "retryable": False}
    return wrapper


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _title_case(value: Optional[str]) -> str:
    return value.strip().title() if value else "Other"


def _as_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _full_name(record: dict) -> str:
    explicit = record.get("name")
    if explicit:
        return str(explicit)
    return f"{record.get('first_name') or ''} {record.get('last_name') or ''}".strip()


def _matches(record: dict, needle: str, fields: tuple[str, ...]) -> bool:
    n = needle.lower().strip()
    if not n:
        return False
    if "cnic" in fields and re.fullmatch(r"(?:\d{13}|\d{5}-\d{7}-\d)", n):
        return _same_cnic(record.get("cnic"), n)
    for f in fields:
        v = record.get(f)
        if v and n in str(v).lower():
            return True
    return n in _full_name(record).lower()


def _same_cnic(a: Any, b: Any) -> bool:
    """CNICs compared on their digits, so 3630200721388 and 36302-0072138-8 are the same person."""
    da, db = re.sub(r"\D", "", str(a or "")), re.sub(r"\D", "", str(b or ""))
    return bool(da) and da == db


def _find_customer(customers: list[dict], cnic: Optional[str], name: Optional[str]) -> Optional[dict]:
    # A CNIC names exactly one person. When it matches nobody, falling back to the name would land on
    # whichever namesake comes first (two "Usman Khan"s), so a given CNIC is the whole answer.
    if cnic and re.search(r"\d", str(cnic)):
        return next((c for c in customers if _same_cnic(c.get("cnic"), cnic)), None)
    name = name or cnic  # a "CNIC" with no digits is the model passing the name in the wrong field
    if name:
        return next((c for c in customers if _matches(c, name, ("first_name", "last_name", "cnic"))), None)
    return None


def _find_case(
    cases: list[dict],
    case_number: Optional[str] = None,
    cnic: Optional[str] = None,
    applicant_name: Optional[str] = None,
) -> Optional[dict]:
    if case_number:
        # The model sometimes hands back the raw case id it saw in an earlier
        # tool result instead of the human-facing CASE-YYYY-XXXXXX number —
        # accept either.
        exact = next(
            (c for c in cases if c.get("caseNumber") == case_number or _case_id(c) == case_number),
            None,
        )
        if exact:
            return exact
    if cnic and re.search(r"\d", str(cnic)):
        # Same as _find_customer: no case on this CNIC means none — not a namesake's case.
        return next((c for c in cases if _same_cnic(c.get("customer_cnic"), cnic)), None)
    applicant_name = applicant_name or cnic
    if applicant_name:
        return next(
            (c for c in cases if _matches(c, applicant_name, ("applicant_name", "customer_name", "caseNumber"))),
            None,
        )
    return None


def _case_id(case: dict) -> str:
    return case.get("caseld") or case.get("id") or ""


async def _resolve_case(args: dict, ctx: Ctx) -> dict:
    """Shared "which case did they mean?" lookup. Raises with an actionable
    message rather than returning None, so every caller doesn't repeat it."""
    res = await ctx.client.get(ctx.tsvc("/cases"))
    res.raise_for_status()
    case = _find_case(res.json(), args.get("case_number"), args.get("cnic"), args.get("applicant_name"))
    if not case:
        hint = args.get("case_number") or args.get("applicant_name") or args.get("cnic") or "that"
        raise LookupError(f'No case found for "{hint}". Create a case first, or check the spelling.')
    return case


_CLOSED_CASE_STATUSES = {"Rejected", "Closed"}


async def _case_for_open_proposal(args: dict, ctx: Ctx) -> Optional[dict]:
    """The case for a customer (by CNIC) who has an open proposal but no case, opened now. None when they have no
    open proposal — then there is nothing to underwrite and "create a case first" stands."""
    if not args.get("cnic"):
        return None
    cust_res = await ctx.client.get(ctx.tsvc("/customers"))
    cust_res.raise_for_status()
    customer = _find_customer(cust_res.json(), args["cnic"], None)
    if not customer:
        return None
    pol_res = await ctx.client.get(ctx.tsvc(f"/customers/{customer['id']}/policies"))
    pol_res.raise_for_status()
    open_proposals = [p for p in pol_res.json() if p.get("status") in _OPEN_PROPOSAL_STATUSES]
    if not open_proposals:
        return None
    case, _ = await _ensure_case(customer, ctx, sorted(open_proposals, key=_created_key, reverse=True)[0].get("id"))
    return case


async def _assignment_chips(case_id: str, case_no: str, ctx: Ctx) -> list[dict]:
    """"Assign … Underwriter" chips for each specialist review of the case without an underwriter. tenant-service
    refuses the e-application link and every other gate until both are assigned, so these come before Gate 1."""
    try:
        res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/underwriting-tracks"))
        tracks = res.json() if res.status_code == 200 else {}
    except httpx.HTTPError:
        return []
    return [{"label": f"Assign {label} Underwriter", "actionType": "submit",
             "payload": f"Assign the {key} review of case {case_no}"}
            for key, label in (("medical", "Medical"), ("financial", "Financial"))
            if isinstance(tracks.get(key), dict) and not tracks[key].get("reviewer")]


def _underwriters_named(chips: list[dict]) -> str:
    return " and ".join(c["label"].removeprefix("Assign ") for c in chips)


_ASSIGN_FIRST = ("Assign the **{who}** first — no e-application link or other pre-underwriting step can be sent "
                 "until both reviews have an underwriter.")


class PrerequisiteMissing(ValueError):
    pass


async def _require_underwriting_proposal(customer: dict, ctx: Ctx, policy: dict | None) -> None:
    if not policy or not policy.get("id"):
        raise PrerequisiteMissing("Create and submit a proposal before opening an underwriting application.")
    if policy.get("family_policy_id") or policy.get("master_policy_id"):
        return  # member/group processes have their own backend contracts
    if policy.get("status") not in {"Proposed", "UnderReview", "InformationRequested"}:
        raise PrerequisiteMissing("Submit the individual proposal before sending it to underwriting.")
    paid = await ctx.client.get(ctx.tsvc(f"/policies/{policy['id']}/ipp"))
    paid.raise_for_status()
    if paid.json().get("status") != "Realized":
        raise PrerequisiteMissing("Collect the initial premium on the proposal before sending this application to underwriting. Use the existing payment request/proof workflow; do not simulate payment.")


async def _ensure_case(customer: dict, ctx: Ctx, policy_id: Optional[str] = None) -> tuple[dict, bool]:
    """The customer's open underwriting case, opened now when they have none, and whether it was just opened.
    A proposal is worked on its case: without one, Gate 1 (the e-application link) has nothing to attach to.
    A new case is linked to `policy_id` — unlinked, the queue shows it as "Standard Plan" with no cover until Gate 3
    links it lazily."""
    res = await ctx.client.get(ctx.tsvc("/cases"))
    res.raise_for_status()
    mine = [c for c in res.json() if _same_cnic(c.get("customer_cnic"), customer.get("cnic"))]
    open_case = next((c for c in mine if c.get("caseStatus") not in _CLOSED_CASE_STATUSES), None)
    if open_case:
        return open_case, False
    proposals = await ctx.client.get(ctx.tsvc(f"/customers/{customer['id']}/policies"))
    proposals.raise_for_status()
    policy = next((p for p in proposals.json() if str(p.get("id")) == str(policy_id)), None)
    await _require_underwriting_proposal(customer, ctx, policy)
    res = await ctx.client.post(ctx.tsvc("/cases"), json={
        "customer_id": customer["id"], "caseType": "Underwriting", "priorityLevel": "Normal", "sourceChannel": "Online",
        **({"policy_id": policy_id} if policy_id else {}),
    })
    res.raise_for_status()
    return {"customer_name": _full_name(customer), "customer_cnic": customer.get("cnic"), **res.json()}, True


async def _issuance_case(args: dict, ctx: Ctx) -> dict:
    """The case an issuance step runs against. A family policy covers the head and a fully insured spouse, but it
    is issued to the head — on the HEAD's case — never on the spouse's, whichever of them was approved last."""
    case = await _resolve_case(args, ctx)
    try:
        detail = (await ctx.client.get(ctx.tsvc(f"/cases/{_case_id(case)}/detail"))).json()
    except Exception:
        return case
    head = detail.get("family_head_case")
    if not head:
        return case
    res = await ctx.client.get(ctx.tsvc("/cases"))
    res.raise_for_status()
    return next((c for c in res.json() if str(_case_id(c)) == head["case_id"]), case)


def _nav(route: str, entity_id: Optional[str] = None) -> dict:
    """A "take the user here and pop the row" instruction for the frontend."""
    return {"route": build_route(route, entity_id), "entity_id": entity_id or "", "highlight": bool(entity_id)}


def _action(tool: str, entity_type: str, entity_id: str, route: str, label: str) -> dict:
    return {
        "tool_name": tool,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "route": route,
        "label": label,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Navigation & discovery
# ═══════════════════════════════════════════════════════════════════════════

def _anyway_hint() -> str:
    if is_demo():
        return "You can continue anyway (for example in a demo) — choose **Yes, continue anyway** below, or complete the earlier step first."
    return "Complete the earlier step first — it can't be skipped."


def _anyway_chip(payload: str) -> list:
    """The demo-only "continue anyway" chip; nothing outside demo mode."""
    return [{"label": "Yes, continue anyway", "actionType": "submit", "payload": payload}] if is_demo() else []


@handles("navigate_to_page")
async def _navigate(args: dict, ctx: Ctx) -> dict:
    route = (args.get("page_name") or "").strip().lstrip("/")
    page = page_for_route(route)
    if not page:
        return {"success": False, "error": f'"{route}" is not a page in this application.'}
    role = ctx.exec_ctx.role or ""
    if not page_allowed(role, route):
        return {"success": False, "error_code": "forbidden", "retryable": False,
                "error": f"{page.label} isn't part of your workspace, so I can't open it. {workspace_line(role)}".strip()}
    entity_id = args.get("entity_id")
    return {
        "success": True,
        "message": f"Opening {page.label}.",
        "navigate": _nav(route, entity_id),
    }


# Which list endpoint + identifying fields each record type is found through.
# Raw ids are included everywhere: the model frequently echoes back the id a
# create_* tool just returned ("show the case you just created" → the case's
# UUID), and that must resolve just as well as a human-friendly name.
# `gateway` sources are read through the API gateway instead of tenant-service;
# leads have no endpoint of their own and are assembled by _load_leads.
_RECORD_SOURCES: dict[str, dict[str, Any]] = {
    "lead":         {"fields": ("display_id", "id", "cnic", "registration_number", "name", "contact_person", "contact_email")},
    "customer":     {"path": "/customers",        "fields": ("id", "cnic", "first_name", "last_name", "email")},
    "case":         {"path": "/cases",            "fields": ("caseld", "id", "caseNumber", "applicant_name", "customer_name", "customer_cnic")},
    "policy":       {"path": "/policies",         "fields": ("id", "policy_number", "customer_name", "case_number")},
    "claim":        {"path": "/claims",           "fields": ("id", "claim_number", "claimant_name", "policy_number")},
    "user":         {"path": "/users/",           "fields": ("id", "full_name", "email")},
    "organization": {"path": "/organizations",    "fields": ("id", "name", "contact_person", "contact_email")},
    "family":       {"path": "/families",         "fields": ("id", "name", "contact_person")},
    "quote":        {"gateway": "/quotes",        "fields": ("quote_id", "customer_name", "customer_cnic", "plan_label")},
    "plan":         {"path": "/insurance-plans",  "fields": ("id", "name", "product_name", "insurance_type")},
}

# The Leads board's three lanes and the list calls that fill them — the same
# calls, in the same order, that frontend/app/admin/leads/page.tsx makes.
_LEAD_LANES: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("INDIVIDUAL", "IND",  "/customers",     ("full_details", "quick_lead", "not_interested")),
    ("FAMILY",     "FAM",  "/families",      ("in_progress", "new")),
    ("CORPORATE",  "CORP", "/organizations", ("in_progress", "new")),
)
_LEAD_ID_RE = re.compile(r"^(IND|FAM|CORP)-?(\d{4})-?(\d+)$")


def _created_key(row: dict) -> str:
    # ISO timestamps sort chronologically as strings; a missing one sorts first.
    return str(row.get("created_at") or "")


async def _load_leads(ctx: Ctx) -> list[dict]:
    """Every row on the Leads board, tagged with the ID the board shows for it.

    Lead IDs (IND-2610-003, FAM-…, CORP-…) are not stored anywhere: the board
    numbers leads per lane in creation order and stamps each with its own
    created YYMM. Rebuild them the same way so an ID read off the screen
    resolves here. Numbering is over the unfiltered board — with a branch/city/
    date filter applied the board currently renumbers, and its IDs won't match.
    """
    calls = [(lane, prefix, path, category)
             for lane, prefix, path, categories in _LEAD_LANES
             for category in categories]
    responses = await asyncio.gather(*(
        ctx.client.get(ctx.tsvc(path), params={"category": category})
        for _, _, path, category in calls
    ))

    leads: list[dict] = []
    for (lane, prefix, _, _), res in zip(calls, responses):
        res.raise_for_status()
        for row in res.json():
            if row.get("profile_status") == "POLICYHOLDER":
                continue
            leads.append({
                **row,
                "lead_type": lane,
                "lead_status": row.get("profile_status") or "LEAD",
                "_prefix": prefix,
            })

    leads.sort(key=_created_key)  # stable, like the board's Array.sort
    seq: dict[str, int] = {}
    for lead in leads:
        prefix = lead.pop("_prefix")
        seq[prefix] = seq.get(prefix, 0) + 1
        created = _created_key(lead)
        yymm = f"{created[2:4]}{created[5:7]}" if len(created) >= 7 else "0000"
        lead["display_id"] = f"{prefix}-{yymm}-{seq[prefix]:03d}"
    return leads


def _match_lead(leads: list[dict], identifier: str) -> Optional[dict]:
    """Exact lead ID first; then the same lane + sequence number with any YYMM,
    since the board derives YYMM from the browser's timezone and a lead created
    near midnight on the 1st can land in the neighbouring month."""
    wanted = re.sub(r"\s+", "", identifier).upper()
    exact = next((l for l in leads if l["display_id"] == wanted), None)
    if exact:
        return exact
    m = _LEAD_ID_RE.match(wanted)
    if not m:
        return None
    prefix, seq = m.group(1), int(m.group(3))
    return next((l for l in leads if l["display_id"].startswith(prefix + "-")
                 and int(l["display_id"].rsplit("-", 1)[1]) == seq), None)


async def _fetch_records(record_type: str, ctx: Ctx) -> list[dict]:
    if record_type == "lead":
        return await _load_leads(ctx)
    source = _RECORD_SOURCES[record_type]
    url = ctx.gateway(source["gateway"]) if "gateway" in source else ctx.tsvc(source["path"])
    res = await ctx.client.get(url)
    res.raise_for_status()
    return res.json()


def _candidates(record_type: str, rows: list[dict], identifier: str) -> list[dict]:
    """Every record the identifier could mean, best tier only: a lead ID, then
    exact field hits, then substring hits. An exact hit beats a substring one,
    so IND-2610-001 can't land on IND-2610-0012 or "Ali" on "Alina"."""
    if record_type == "lead":
        hit = _match_lead(rows, identifier)
        if hit:
            return [hit]
    fields = _RECORD_SOURCES[record_type]["fields"]
    wanted = identifier.strip().lower()
    exact = [r for r in rows if any(str(r.get(f) or "").lower() == wanted for f in fields)
             or _full_name(r).strip().lower() == wanted]
    return exact or [r for r in rows if _matches(r, identifier, fields)]


def _entity(record_type: str, record: dict, tenant_id: str) -> dict:
    """The canonical identity of a record, for tool results the UI can act on
    without reconstructing ids from prose."""
    raw = _case_id(record) if record_type == "case" else _raw_id(record)
    return {"type": record_type, "id": raw, "tenant_id": tenant_id,
            "reference": _record_id(record_type, record), "label": _describe(record_type, record)}


def _record_id(record_type: str, record: dict) -> str:
    """The value the destination page's highlight param expects — CNIC for the
    customer pages, the case id for the case pages, otherwise something the
    row actually displays so the highlighter's text fallback can find it."""
    if record_type == "customer":
        return str(record.get("cnic") or record.get("id") or "")
    if record_type == "lead":
        # admin/leads opens the detail panel off ?cnic= matched against CNIC /
        # registration number; family leads have neither, so pop the row by ID.
        return str(record.get("cnic") or record.get("registration_number") or record.get("display_id") or "")
    if record_type == "case":
        return _case_id(record)
    if record_type == "policy":
        return str(record.get("policy_number") or record.get("id") or "")
    if record_type == "claim":
        return str(record.get("claim_number") or record.get("id") or "")
    if record_type == "quote":
        return str(record.get("customer_cnic") or record.get("quote_id") or "")
    return str(record.get("id") or "")


def _raw_id(record: dict) -> str:
    return str(record.get("id") or record.get("quote_id") or "")


def _describe(record_type: str, record: dict) -> str:
    if record_type == "lead":
        return (f"{record.get('display_id')} — {_full_name(record) or 'unnamed'} "
                f"({record.get('lead_type', '').lower()}, {record.get('lead_status')})")
    if record_type == "case":
        return f"{record.get('caseNumber')} — {record.get('applicant_name') or record.get('customer_name') or 'unknown applicant'}"
    if record_type == "customer":
        return f"{_full_name(record)} (" + (f"CNIC {record['cnic']}" if record.get('cnic') else f"customer ID {record.get('id')}; no CNIC recorded") + ")"
    if record_type == "policy":
        return (f"{record.get('policy_number') or 'unnumbered policy'} — {record.get('customer_name') or '—'} · "
                f"{record.get('product_name') or '—'} ({record.get('status')})")
    if record_type == "claim":
        return f"{record.get('claim_number')} — {record.get('claimant_name') or '—'} ({_claim_status(record)})"
    if record_type == "quote":
        return f"{record.get('customer_name') or '—'} — {record.get('plan_label') or 'quote'} ({record.get('status')})"
    if record_type == "user":
        return f"{record.get('full_name')} <{record.get('email')}>"
    return _full_name(record) or str(record.get("id"))


async def _search_all(ctx: Ctx, query: str, targets: list[str], unavailable: Optional[list[str]] = None) -> list[dict]:
    """Search several record types at once. One unavailable collection
    shouldn't sink the whole search; the types that could not be read are
    appended to `unavailable`, so "nothing found" is never claimed for them."""
    unavailable = unavailable if unavailable is not None else []
    async def one(record_type: str) -> list[dict]:
        try:
            rows = await _fetch_records(record_type, ctx)
        except httpx.HTTPError:
            unavailable.append(record_type)
            return None
        fields = _RECORD_SOURCES[record_type]["fields"]
        found = [r for r in rows if _matches(r, query, fields)]
        if record_type == "lead":
            lead = _match_lead(rows, query)
            if lead and lead not in found:
                found.insert(0, lead)
        return [{"type": record_type, "label": _describe(record_type, r),
                 "id": _record_id(record_type, r), "_raw": _raw_id(r)} for r in found]

    per_type = await asyncio.gather(*(one(t) for t in targets if t in _RECORD_SOURCES))
    hits = [h for group in per_type if group is not None for h in group]

    # An unconverted customer / family / organization is also a lead. Keep the
    # lead hit — it carries the ID the user sees on the board — and drop the twin.
    lead_ids = {h["_raw"] for h in hits if h["type"] == "lead"}
    hits = [h for h in hits if h["type"] == "lead" or h["_raw"] not in lead_ids]
    for h in hits:
        h.pop("_raw")
    return hits[:20]


@handles("show_record")
async def _show_record(args: dict, ctx: Ctx) -> dict:
    record_type = (args.get("record_type") or "").strip()
    identifier = (args.get("identifier") or "").strip()

    role = ctx.exec_ctx.role or ""
    if record_type in _RECORD_SOURCES and page_for_record(record_type) and not page_for_record_for(record_type, role):
        return {"success": False, "error_code": "forbidden", "retryable": False,
                "error": f"{record_type.title()} records aren't part of your workspace, so I can't look one up. {workspace_line(role)}".strip()}
    page = page_for_record_for(record_type, role)
    if record_type not in _RECORD_SOURCES or not page:
        return {"success": False, "error": f"I can't look up '{record_type}' records yet."}

    try:
        rows = await _fetch_records(record_type, ctx)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (401, 403):
            return {"success": False, "error_code": "forbidden", "retryable": False,
                    "error": f"You don't have access to {record_type} records, so I can't look this up."}
        raise
    found = _candidates(record_type, rows, identifier)
    if len(found) > 1:
        raise ChoiceNeeded(
            f'{len(found)} {record_type} records match "{identifier}". Which one do you mean?',
            [{"label": _describe(record_type, r)[:60], "actionType": "submit",
              "payload": f"Show me the {record_type} {_record_id(record_type, r)}"} for r in found[:6]])
    match = found[0] if found else None
    if not match:
        # Users often name the wrong type ("lead CASE-2026-…"). Before calling
        # it missing, see whether the identifier is some other kind of record.
        elsewhere = await _search_all(ctx, identifier, record_types_for(role, [t for t in _RECORD_SOURCES if t != record_type]))
        if elsewhere:
            lines = "\n".join(f"- **{h['type']}** — {h['label']}" for h in elsewhere[:5])
            return {
                "success": False,
                "message": f'No {record_type} matching "{identifier}", but it matches:\n{lines}',
                "results": elsewhere,
                "quick_actions": [
                    {"label": f"Show {h['label'][:28]}", "actionType": "submit",
                     "payload": f"Show me the {h['type']} {h['label']}"}
                    for h in elsewhere[:3]
                ],
            }
        return {
            "success": False,
            "message": f'No {record_type} matching "{identifier}". It may not exist yet.',
            "quick_actions": [
                {"label": f"View all {page.label}", "actionType": "navigate", "payload": page.route},
            ],
        }

    entity_id = _record_id(record_type, match)
    label = _describe(record_type, match)
    route = (f"{page.route}?customer_id={_raw_id(match)}"
             if record_type == 'customer' and not match.get('cnic') else build_route(page.route, entity_id))
    return {
        "success": True,
        "message": f"Found **{label}** — opening {page.label} and highlighting it.",
        "record": match,
        "entity": _entity(record_type, match, ctx.tenant_id),
        "navigate": {"route": route, "entity_id": entity_id, "highlight": True},
        "last_action": _action("show_record", record_type, entity_id, route, f"Showing {label}"),
    }


@handles("search_records")
async def _search_records(args: dict, ctx: Ctx) -> dict:
    query = (args.get("query") or "").strip()
    only = args.get("record_type")
    unavailable: list[str] = []
    # Only the record types this role's workspace holds (a Claims Manager searches claims, a specialist cases).
    types = record_types_for(ctx.exec_ctx.role or "", [only] if only else list(_RECORD_SOURCES))
    if not types:
        return {"success": False, "error_code": "forbidden", "retryable": False, "results": [],
                "error": f"{only.title()} records aren't part of your workspace, so I can't search them."}
    hits = await _search_all(ctx, query, types, unavailable)
    gap = (f"\n\n⚠️ Couldn't search {', '.join(unavailable)} right now — those results may be missing."
           if unavailable else "")

    if not hits:
        if unavailable and (only or len(unavailable) == len(_RECORD_SOURCES)):
            return {"success": False, "error_code": "service_unavailable", "retryable": True, "results": [],
                    "error": f'Search is unavailable right now, so I can\'t tell whether "{query}" exists.'}
        return {"success": True, "message": f'Nothing matched "{query}".{gap}', "results": [],
                "unavailable_types": unavailable}

    lines = "\n".join(f"- **{h['type']}** — {h['label']}" for h in hits[:10])
    return {
        "success": True,
        "message": f"Found {len(hits)} match(es) for \"{query}\":\n{lines}{gap}",
        "results": hits,
        "unavailable_types": unavailable,
        "quick_actions": [
            {"label": f"Show {h['label'][:28]}", "actionType": "submit",
             "payload": f"Show me the {h['type']} {h['label']}"}
            for h in hits[:3]
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Read / list
# ═══════════════════════════════════════════════════════════════════════════

_LEAD_STATUS_LABELS = {
    "LEAD": "New Lead",
    "PROSPECT": "Prospect",
    "DRAFT": "Draft",
    "UNDERWRITING_READY": "Ready for Underwriting",
    "NOT_INTERESTED": "Not Interested",
    "POLICYHOLDER": "Policyholder",
}


def _lead_status_label(value: str) -> str:
    return _LEAD_STATUS_LABELS.get(value, value.replace("_", " ").title())


async def _filter_brought_by(rows: list[dict], who: str, ctx: Ctx) -> tuple[list[dict], Optional[str]]:
    """Keep leads whose acquisition source (the board's Source filter) or assigned
    agent matches `who`. Returns (rows, " brought in by …") or (rows, None) when
    nothing by that name exists — so "none found" is never confused with "zero leads"."""
    needle = who.lower().strip()
    sources = [s for s in (await _fetch_acquisition_sources(ctx) or [])
               if _matches(s, needle, ("name", "code", "partner_name"))]
    # Non-admins can't read the sources list, but customer rows embed their source.
    embedded = {str(r["acquisition_source"]["id"]): r["acquisition_source"] for r in rows
                if isinstance(r.get("acquisition_source"), dict)
                and _matches(r["acquisition_source"], needle, ("name", "code", "partner_name"))}
    source_names = {str(s["id"]): s.get("name") for s in [*sources, *embedded.values()]}
    try:
        agents = [u for u in await _list_agent_users(ctx) if _matches(u, needle, ("full_name", "email"))]
    except httpx.HTTPError:
        agents = []
    agent_ids = {str(u["id"]) for u in agents}
    if not source_names and not agent_ids:
        return rows, None

    def source_id(row: dict) -> str:
        return str(row.get("acquisition_source_id") or (row.get("acquisition_source") or {}).get("id") or "")

    kept = [r for r in rows if source_id(r) in source_names or str(r.get("assigned_agent_id") or "") in agent_ids]
    names = sorted({n for n in source_names.values() if n} | {u.get("full_name") for u in agents if u.get("full_name")})
    return kept, " brought in by " + ", ".join(names)


@handles("list_leads")
async def _list_leads(args: dict, ctx: Ctx) -> dict:
    if args.get("record_scope") == "policyholders":
        return await _list_policyholders(args, ctx)
    if args.get("record_scope") == "customers":
        return await _list_customers(args, ctx)
    rows = await _load_leads(ctx)
    brought_by = ""
    if args.get("brought_by"):
        rows, brought_by = await _filter_brought_by(rows, args["brought_by"], ctx)
        if brought_by is None:
            return {"success": False, "total": None,
                    "message": f"No acquisition source or agent matches \"{args['brought_by']}\", so leads "
                               "can't be filtered by them. Check the name with list_acquisition_sources.",
                    "quick_actions": [{"label": "Open Acquisition Sources", "actionType": "navigate",
                                       "payload": "admin/acquisition-sources"}]}
    if args.get("lead_type"):
        rows = [r for r in rows if r["lead_type"] == args["lead_type"]]
    if args.get("search"):
        rows = [r for r in rows if _matches(r, args["search"],
                _RECORD_SOURCES["lead"]["fields"] + ("first_name", "last_name"))]
    # Newest first, like the board shows them; IDs were numbered oldest-first above.
    rows.sort(key=_created_key, reverse=args.get("sort", "newest") != "oldest")
    total = len(rows)
    limit = max(1, min(100, int(args.get("limit") or 20)))
    offset = max(0, int(args.get("offset") or 0))
    shown = [{**row, "status_label": _lead_status_label(row["lead_status"]),
              "type_label": row["lead_type"].title()} for row in rows[offset:offset + limit]]
    def cell(value: Any) -> str:
        return str(value if value is not None and value != "" else "—").replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    table = ["| Lead ID | Name | Type | Status | Occupation | Declared Income (PKR) | Added |",
             "| --- | --- | --- | --- | --- | ---: | --- |"]
    for row in shown:
        income = row.get("declared_income")
        if isinstance(income, (int, float)):
            income = f"{income:,.0f}"
        values = (row["display_id"], _full_name(row), row["type_label"],
                  row["status_label"], row.get("occupation"), income, _created_key(row)[:10])
        table.append("| " + " | ".join(cell(value) for value in values) + " |")
    lines = "\n".join(table)
    message = f"{total} lead(s){brought_by} match."
    if shown:
        message += f" Showing {offset + 1}–{offset + len(shown)}:\n\n{lines}"
    elif total:
        message += " No leads on this page; use a smaller offset."
    return {
        "success": True, "message": message, "leads": shown, "total": total,
        "offset": offset, "has_more": offset + len(shown) < total,
        "quick_actions": [{"label": "Open Leads", "actionType": "navigate", "payload": "admin/leads"}],
    }


async def _list_policyholders(args: dict, ctx: Ctx) -> dict:
    # Same three active-category queries used by the Policy Holders directory.
    sources = [("individual", "/customers"), ("family", "/families"), ("organization", "/organizations")]
    responses = await asyncio.gather(*(ctx.client.get(ctx.tsvc(path), params={"category": "active"})
                                       for _, path in sources))
    rows = []
    for (segment, _), response in zip(sources, responses):
        response.raise_for_status()
        rows.extend({**row, "segment": segment,
                     "type_label": {"individual": "Individual", "family": "Family", "organization": "Corporate"}[segment]}
                    for row in response.json())
    if args.get("segment"):
        rows = [r for r in rows if r["segment"] == args["segment"]]
    if args.get("search"):
        rows = [r for r in rows if _matches(r, args["search"],
                ("name", "first_name", "last_name", "cnic", "registration_number", "active_policy_number"))]
    rows.sort(key=_created_key, reverse=True)
    total = len(rows)
    offset = max(0, int(args.get("offset") or 0))
    limit = max(1, min(100, int(args.get("limit") or 20)))
    shown = rows[offset:offset + limit]
    def cell(value):
        return str(value or "—").replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")
    table = ["| Name | Type | CNIC / Registration No. | Policy No. |",
             "| --- | --- | --- | --- |"]
    for row in shown:
        table.append("| " + " | ".join(cell(v) for v in
                     (_full_name(row), row["type_label"], row.get("cnic") or row.get("registration_number"),
                      row.get("active_policy_number"))) + " |")
    message = f"{total} policyholder(s) with active coverage."
    if shown:
        message += f" Showing {offset + 1}–{offset + len(shown)}:\n\n" + "\n".join(table)
    return {"success": True, "message": message, "policyholders": shown, "total": total,
            "offset": offset, "has_more": offset + len(shown) < total,
            "quick_actions": [{"label": "Open Policy Holders", "actionType": "navigate", "payload": "admin/policyholders"}]}


@handles("list_customers")
async def _list_customers(args: dict, ctx: Ctx) -> dict:
    res = await ctx.client.get(ctx.tsvc("/customers"))
    res.raise_for_status()
    rows = res.json()

    if args.get("search"):
        rows = [r for r in rows if _matches(r, args["search"], ("cnic", "first_name", "last_name"))]
    if args.get("segment"):
        rows = [r for r in rows if (r.get("segment") or "individual") == args["segment"]]

    limit = int(args.get("limit") or 10)
    shown = rows[:limit]
    if not shown:
        return {"success": True, "message": "No customers match that.", "customers": [], "total": 0}

    lines = "\n".join(f"- **{_full_name(r)}** — {r.get('cnic')} · {r.get('occupation') or 'n/a'}" for r in shown)
    return {
        "success": True,
        "message": f"{len(rows)} customer(s):\n{lines}" + ("\n…" if len(rows) > limit else ""),
        "customers": shown,
        "total": len(rows),
        "quick_actions": [{"label": "Open Leads", "actionType": "navigate", "payload": "admin/leads"}],
    }


@handles("list_cases")
async def _list_cases(args: dict, ctx: Ctx) -> dict:
    res = await ctx.client.get(ctx.tsvc("/cases"))
    res.raise_for_status()
    rows = res.json()

    if args.get("status"):
        rows = [r for r in rows if r.get("caseStatus") == args["status"]]
    if args.get("case_type"):
        rows = [r for r in rows if r.get("caseType") == args["case_type"]]

    limit = int(args.get("limit") or 10)
    shown = rows[:limit]
    if not shown:
        return {"success": True, "message": "No cases match that filter.", "cases": []}

    lines = "\n".join(
        f"- **{r.get('caseNumber')}** — {r.get('applicant_name') or r.get('customer_name') or '—'} · {r.get('caseStatus')}"
        for r in shown
    )
    return {
        "success": True,
        "message": f"{len(rows)} case(s):\n{lines}" + ("\n…" if len(rows) > limit else ""),
        "cases": shown,
        "quick_actions": [{"label": "Open Underwriting", "actionType": "navigate", "payload": "underwriting"}],
    }


def _initial_premium_line(payment: dict) -> str:
    """One line on the proposal's initial premium, as the proposal's payment step shows it."""
    status = payment.get("status")
    if status == "Realized":
        amount = _as_float(payment.get("amount")) or 0
        when = str(payment.get("realized_at") or "")[:10]
        via = ", ".join(x for x in (payment.get("method"), payment.get("reference") and f"ref {payment['reference']}") if x)
        return (f"Initial premium **received**: PKR {amount:,.0f}" + (f" on {when}" if when else "")
                + (f" ({via})" if via else "") + ". The application can now go to underwriting.\n\n")
    if status == "Initiated":
        due = _as_float(payment.get("amount_due") or payment.get("amount"))
        return ("Initial premium **requested, not yet received**" + (f" — PKR {due:,.0f} due" if due else "") + ".\n\n")
    if status and status != "NotStarted":
        return f"Initial premium: **{_readable_label(status)}**.\n\n"
    return "Initial premium: **not yet requested**.\n\n"


@handles("get_case_details")
async def _get_case_details(args: dict, ctx: Ctx) -> dict:
    try:
        case = await _resolve_case(args, ctx)
    except LookupError:
        # An application exists before an underwriting case does. Read its
        # live customer and proposal records instead of calling it missing.
        customers_res = await ctx.client.get(ctx.tsvc("/customers"))
        customers_res.raise_for_status()
        customer = _find_customer(customers_res.json(), args.get("cnic"), args.get("applicant_name"))
        if not customer:
            raise
        policies_res = await ctx.client.get(ctx.tsvc(f"/customers/{customer['id']}/policies"))
        policies_res.raise_for_status()
        policies = policies_res.json()
        # Her plan is the one the Proposals page shows against her name: the newest proposal. Older ones it hides
        # are left out here too, or the model lists several "plans" for one customer.
        policy = max(policies, key=_created_key) if policies else {}
        status = policy.get("status")
        stages = {"Quoted": "Proposal Draft", "Draft": "Proposal Draft", "Proposed": "Proposal Submitted",
                  "UnderReview": "Proposal Under Review", "InformationRequested": "Proposal — Information Requested",
                  "Approved": "Proposal Approved", "AcceptedWithLoadings": "Proposal Approved",
                  "Declined": "Proposal Declined", "PendingPayment": "Policy Issuance — Awaiting Payment",
                  "Issued": "Policy Issued", "Active": "Active Policy"}
        stage = stages.get(status, "Proposal Draft — Generation Pending" if customer.get("profile_status") == "DRAFT" else "Lead — Ready for Proposal")
        plan = ({k: policy.get(k) for k in ("id", "product_name", "insurance_type", "coverage_amount", "term_years", "status")}
                if policy else None)
        plan_line = (f"Plan: **{policy.get('product_name')}** — PKR {_as_float(policy.get('coverage_amount')) or 0:,.0f} "
                     f"over {policy.get('term_years')} years.\n\n" if policy.get("product_name") else "")
        # The initial premium is taken on the proposal before any case exists, so it is read from the proposal —
        # without this a received payment was reported as "no payment recorded".
        payment, payment_line = None, ""
        if policy.get("id"):
            ipp_res = await ctx.client.get(ctx.tsvc(f"/policies/{policy['id']}/ipp"))
            if ipp_res.status_code == 200:
                payment = ipp_res.json()
                payment_line = _initial_premium_line(payment)
        return {"success": True, "application_stage": stage, "customer": customer, "plan": plan,
                "initial_premium": payment, "underwriting_case": None,
                "message": f"**{_full_name(customer)}** is at **{stage}**.\n\n" + plan_line +
                           (f"Proposal status: **{_readable_label(status)}**.\n\n" if status else "") + payment_line +
                           "An underwriting case has not been opened. The application remains in Proposals until it is sent to underwriting.",
                "quick_actions": [{"label": "Open Proposals", "actionType": "navigate", "payload": "proposal"}]}
    case_id = _case_id(case)
    res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    res.raise_for_status()
    detail = res.json()
    customer = detail.get("customer") or {}
    policy = detail.get("policy") or {}
    assessment = detail.get("latest_assessment") or {}
    policy_status = policy.get("status")
    if policy_status == "Active":
        stage = "Active Policy"
    elif policy_status in {"Issued", "PendingPayment"} or case.get("caseStatus") == "Approved":
        stage = "Policy Issuance"
    elif assessment:
        stage = "Underwriting"
    else:
        stage = "Pre-Underwriting"

    state = application_state(case)
    blockers = "".join(f"\n  - {b}" for b in state["blockers"])
    return {
        "success": True,
        "entity": {"type": "application", "id": case_id, "tenant_id": ctx.tenant_id,
                   "reference": case.get("caseNumber"), "label": _full_name(customer) or case.get("applicant_name"),
                   "customer_id": case.get("customer_id"), "policy_id": case.get("policy_id")},
        "state": state,
        "message": (
            f"**{case.get('caseNumber')}** — {_full_name(customer) or '—'}\n"
            f"- Application stage: **{stage}**\n"
            + (f"- Blocked by:{blockers}\n" if blockers else "")
            + f"- Status: {case.get('caseStatus')}\n"
            f"- Type: {case.get('caseType')} · Priority: {case.get('priorityLevel')}\n"
            f"- Product: {policy.get('product_name') or 'no proposal yet'}\n"
            f"- AI decision: {assessment.get('ai_decision') or 'not assessed yet'}"
        ),
        "case": detail,
        "application_stage": stage,
        # The application's own view, inline in the chat — a status question never leaves the conversation.
        "navigate": {"route": f"case/{case_id}", "entity_id": "", "highlight": False, "embed": True},
        "quick_actions": [
            *[{k: a[k] for k in ("label", "actionType", "payload")} for a in state["allowed_actions"][:3]],
            {"label": "View Application", "actionType": "embed", "payload": f"case/{case_id}"},
        ],
    }


def upload_documents_action(case_id: str, case_number: str, cnic: str, missing: list[str]) -> dict:
    """One button for all of a case's missing documents. The web UI answers it
    with a popup that has a slot per document type (PDF / PNG / JPG), instead of
    a separate button — and file picker — for each one."""
    return {
        "label": "Upload Documents",
        "actionType": "upload",
        "payload": json.dumps({
            "document_types": list(missing),
            "cnic": cnic or "",
            "case_number": case_number or "",
            "case_id": case_id,
        }),
    }


@handles("get_document_checklist")
async def _get_document_checklist(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)
    res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/document-checklist"))
    res.raise_for_status()
    cl = res.json()
    required = cl.get("required") or []

    # The checklist counts any file of the type as received; the file's own OCR
    # state decides whether it actually counts (a rejected read needs a re-upload).
    files: dict[str, list[dict]] = {}
    try:
        art = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/artifacts"))
        art.raise_for_status()
        for a in art.json():
            if not a.get("claim_id"):
                files.setdefault(a.get("document_type"), []).append(a)
    except httpx.HTTPError:
        files = {}
    rows = []
    for doc in required:
        statuses = [f.get("status") for f in files.get(doc, [])]
        if not statuses:
            state = "received" if doc in (cl.get("received") or []) else "missing"
        elif "Accepted" in statuses:
            state = "accepted"
        elif any(st not in ("Rejected", "Re-submission Requested") for st in statuses):
            state = "processing"
        else:
            state = "rejected"
        rows.append({"code": doc, "state": state,
                     "evidence_ids": [f["id"] for f in files.get(doc, []) if f.get("status") == "Accepted"]})
    missing = [r["code"] for r in rows if r["state"] in ("missing", "rejected")]
    received = [r["code"] for r in rows if r["state"] not in ("missing", "rejected")]
    cl = {**cl, "missing": missing, "received": received, "requirements": rows}

    icon = {"accepted": "✅", "received": "✅", "processing": "⏳", "rejected": "🔁", "missing": "❌"}
    note = {"processing": " (still being read)", "rejected": " (unreadable — upload a clearer copy)", "missing": " (missing)"}
    body = f"Documents for **{case.get('caseNumber')}**:\n"
    body += "".join(f"- {icon[r['state']]} {r['code']}{note.get(r['state'], '')}\n" for r in rows)
    body += "\nAll required documents are in — the assessment can run." if not missing else \
            f"\n{len(missing)} document(s) still needed before the assessment can run."

    if not missing:
        return {
            "success": True,
            "message": body,
            "checklist": cl,
            "quick_actions": [
                {"label": "Run Risk Assessment", "actionType": "submit",
                 "payload": f"Run risk assessment for case {case.get('caseNumber')}"}
            ],
        }

    upload_actions = [upload_documents_action(case_id, case.get("caseNumber") or "", case.get("customer_cnic") or args.get("cnic") or "", missing)]
    return {
        "success": False,
        "message": body,
        "checklist": cl,
        "quick_actions": upload_actions + [{"label": "Retry Risk Assessment", "actionType": "submit", "payload": f"I've uploaded the documents. Please re-check and run the risk assessment for CNIC {case.get('customer_cnic') or args.get('cnic')}."}]
    }



@handles("list_artifacts")
async def _list_artifacts(args: dict, ctx: Ctx) -> dict:
    # Artifacts are exposed per-case, so fan out across cases and flatten.
    cases_res = await ctx.client.get(ctx.tsvc("/cases"))
    cases_res.raise_for_status()

    artifacts: list[dict] = []
    for case in cases_res.json()[:25]:
        try:
            r = await ctx.client.get(ctx.tsvc(f"/cases/{_case_id(case)}/artifacts"))
            r.raise_for_status()
        except httpx.HTTPError:
            continue
        for a in r.json():
            a["case_number"] = case.get("caseNumber")
            artifacts.append(a)

    if args.get("status"):
        artifacts = [a for a in artifacts if a.get("status") == args["status"]]

    limit = int(args.get("limit") or 10)
    shown = artifacts[:limit]
    if not shown:
        return {"success": True, "message": "No documents found.", "artifacts": []}

    lines = "\n".join(f"- **{a.get('name') or a.get('file_name')}** — {a.get('status')} ({a.get('case_number')})" for a in shown)
    return {
        "success": True,
        "message": f"{len(artifacts)} document(s):\n{lines}",
        "artifacts": shown,
        "quick_actions": [{"label": "Open Artifacts", "actionType": "navigate", "payload": "artifacts"}],
    }


# ── User management (Admin) ──────────────────────────────────────────────────
# The same /tenants/{t}/users endpoints the User Management screen uses; tenant-service enforces who may do what
# (Admins only, no SuperAdmin grants, nobody locks themselves out), so a refusal is passed on in its own words.

async def _roles(ctx: Ctx) -> list[dict]:
    res = await ctx.client.get(f"{TENANT_SERVICE_URL}/roles")
    res.raise_for_status()
    return res.json()


def _assignable_roles(roles: list[dict], ctx: Ctx) -> list[dict]:
    """Roles this caller may give someone: every role but SuperAdmin, which only a SuperAdmin grants."""
    return [r for r in roles if r["name"] != "SuperAdmin" or ctx.exec_ctx.role == "SuperAdmin"]


def _role_named(roles: list[dict], name: str) -> Optional[dict]:
    """A role by name, forgiving case, spaces and a trailing 's' ("medical underwriters", "claimsmanager")."""
    key = re.sub(r"[\s_-]+", "", (name or "").casefold()).rstrip("s")
    return next((r for r in roles if re.sub(r"[\s_-]+", "", r["name"].casefold()).rstrip("s") == key), None)


async def _users_with_roles(ctx: Ctx) -> list[dict]:
    """The tenant's users, each with its role's name resolved from role_id. Admins get everyone, active or not
    (the admin-only list); other roles allowed to list users (a ClaimsManager seeing their adjusters) get the
    directory of active users, which is all tenant-service lets them read."""
    admin = ctx.exec_ctx.role in ("Admin", "SuperAdmin")
    res = await ctx.client.get(ctx.tsvc("/users/" if admin else "/users/directory"))
    res.raise_for_status()
    names = {r["id"]: r["name"] for r in await _roles(ctx)}
    return [{**u, "role_name": names.get(u.get("role_id"), "—")} for u in res.json()]


def _user_line(u: dict) -> str:
    state = "" if u.get("is_active") else " · *inactive*"
    return f"- **{u.get('full_name')}** — {u.get('email')} · {u.get('role_name')}{state}"


def _api_refusal(res, fallback: str) -> Optional[dict]:
    """A failed tenant-service call as a user-facing answer, or None when it succeeded."""
    if res.status_code < 400:
        return None
    try:
        detail = res.json().get("detail")
    except Exception:  # noqa: BLE001
        detail = None
    return {"success": False, "message": detail if isinstance(detail, str) else fallback}


_ME = {"me", "myself", "my account", "my own account", "mine", "self", "my user"}


async def _pick_user_for(ctx: Ctx, needle: str, verb: str) -> dict:
    """_pick_user, where "me" / "my account" is the signed-in user (the API decides what they may do to it)."""
    users = await _users_with_roles(ctx)
    if (needle or "").strip().casefold() in _ME:
        me = await _current_user(ctx)
        found = next((u for u in users if u.get("id") == me.get("id")), None)
        if found:
            return found
    return _pick_user(users, needle, verb)


def _pick_user(users: list[dict], needle: str, verb: str) -> dict:
    """The one user a name/email points at. Several matches become a choice; none, a clear miss."""
    needle = (needle or "").strip()
    key = needle.casefold()
    # Best match wins: the exact email or name, then a name word or email that starts with what was typed
    # ("Ali" → Ali Raza, not Zainab Malik), and only then any substring.
    exact = [u for u in users if key in ((u.get("email") or "").casefold(), (u.get("full_name") or "").casefold())]
    prefix = [u for u in users if key and (
        any(word.startswith(key) for word in (u.get("full_name") or "").casefold().split())
        or (u.get("full_name") or "").casefold().startswith(key) or (u.get("email") or "").casefold().startswith(key))]
    hits = exact or prefix or [u for u in users if _matches(u, needle, ("full_name", "email"))]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise LookupError(f'No user found for "{needle}". Try "list users" to see who is there.')
    raise ChoiceNeeded(f'More than one user matches "{needle}". Which one should I {verb}?', [
        {"label": f"{u.get('full_name')} ({u.get('email')})", "actionType": "submit",
         "payload": f"{verb.capitalize()} the user {u.get('email')}"} for u in hits[:6]])


@handles("list_assignable_users")
async def _list_assignable_users(args: dict, ctx: Ctx) -> dict:
    """Not model-facing: the active users work can be given to, with role names, for the assign-case picker.
    Reads the directory (any tenant member may), so it works for an Underwriter as well as an Admin."""
    res = await ctx.client.get(ctx.tsvc("/users/directory"))
    res.raise_for_status()
    names = {r["id"]: r["name"] for r in await _roles(ctx)}
    return {"success": True, "users": [{**u, "role_name": names.get(u.get("role_id"), "—")} for u in res.json()]}


@handles("list_users")
async def _list_users(args: dict, ctx: Ctx) -> dict:
    rows = await _users_with_roles(ctx)
    if args.get("role"):
        role = _role_named(await _roles(ctx), args["role"])
        rows = [u for u in rows if role and u.get("role_id") == role["id"]]
    status = args.get("status") or "all"
    if status != "all":
        rows = [u for u in rows if bool(u.get("is_active")) == (status == "active")]
    if args.get("search"):
        rows = [u for u in rows if _matches(u, args["search"], ("full_name", "email", "username"))]
    if not rows:
        return {"success": True, "message": "No users match that.", "users": [],
                "quick_actions": [{"label": "Add a user", "actionType": "submit", "payload": "Add a new user"}]}

    rows.sort(key=lambda u: (not u.get("is_active"), u.get("role_name") or "", (u.get("full_name") or "").casefold()))
    lines = "\n".join(_user_line(u) for u in rows[:20])
    more = f"\n…and {len(rows) - 20} more." if len(rows) > 20 else ""
    return {
        "success": True,
        "message": f"{len(rows)} user(s):\n{lines}{more}",
        "users": rows,
        "quick_actions": [{"label": "Open Users", "actionType": "navigate", "payload": "admin/users"}],
    }


def _simple_list(path: str, route: str, noun: str):
    """Most list endpoints only differ by URL and noun — build the handler."""
    async def handler(args: dict, ctx: Ctx) -> dict:
        res = await ctx.client.get(ctx.tsvc(path))
        res.raise_for_status()
        rows = res.json()
        if not rows:
            return {"success": True, "message": f"No {noun} yet.", "items": []}
        lines = "\n".join(f"- **{_full_name(r) or r.get('product_name') or r.get('id')}**" for r in rows[:15])
        return {
            "success": True,
            "message": f"{len(rows)} {noun}:\n{lines}",
            "items": rows,
            "quick_actions": [{"label": f"Open {noun.title()}", "actionType": "navigate", "payload": route}],
        }
    return handler


_HANDLERS["list_organizations"] = _simple_list("/organizations", "admin/organizations", "organizations")
_HANDLERS["list_family_groups"] = _simple_list("/families", "admin/families", "family groups")
_HANDLERS["list_insurance_plans"] = _simple_list("/insurance-plans", "plans", "insurance plans")


# Match the labels used on the Proposals page.
_INSURANCE_TYPE_LABELS = {
    "TERM_LIFE": "Term Life",
    "WHOLE_LIFE": "Whole Life",
    "ENDOWMENT": "Endowment / Savings Plan",
    "CHILD_EDUCATION_MARRIAGE": "Child Education & Marriage Plan",
    "GROUP_LIFE": "Group Life",
    "SAVINGS": "Savings / Investment Plan",
    "SINGLE_PREMIUM": "Single Premium Investment",
    "HEALTH_CASH": "Hospital Cash / Health Plan",
}


def _readable_label(value: Any) -> str:
    if value is None or value == "":
        return "—"
    text = str(value)
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return text.replace("_", " ").strip().title()


@handles("list_quotes")
async def _list_quotes(args: dict, ctx: Ctx) -> dict:
    res = await ctx.client.get(ctx.gateway("/quotes"))
    res.raise_for_status()
    rows = res.json()
    if not rows:
        return {"success": True, "message": "No quotations generated yet.", "quotes": []}
    rows = [{**q,
             "insurance_type_label": _INSURANCE_TYPE_LABELS.get(q.get("insurance_type"), _readable_label(q.get("insurance_type"))),
             "status_label": _readable_label(q.get("status"))} for q in rows]
    def cell(value: Any) -> str:
        return str(value if value is not None and value != "" else "—").replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    table = ["| Customer Name | Coverage Amount (PKR) | Insurance Type | Status |",
             "| --- | ---: | --- | --- |"]
    for q in rows[:10]:
        coverage = q.get("coverage_amount")
        if isinstance(coverage, (int, float)):
            coverage = f"{coverage:,.0f}"
        values = (q.get("customer_name") or q.get("customer_id"), coverage,
                  q["insurance_type_label"], q["status_label"])
        table.append("| " + " | ".join(cell(value) for value in values) + " |")
    lines = "\n".join(table)
    return {
        "success": True,
        "message": f"{len(rows)} quotation(s) — showing {min(len(rows), 10)}:\n\n{lines}",
        "quotes": rows,
        "quick_actions": [{"label": "Open Proposals", "actionType": "navigate", "payload": "proposal"}],
    }


@handles("get_risk_assessment")
async def _get_risk_assessment(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)
    res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    res.raise_for_status()
    a = (res.json() or {}).get("latest_assessment")
    if not a:
        return {
            "success": True,
            "message": f"**{case.get('caseNumber')}** hasn't been assessed yet.",
            "quick_actions": [{"label": "Run Risk Assessment", "actionType": "submit",
                               "payload": f"Run risk assessment for case {case.get('caseNumber')}"}],
        }

    reasons = "\n".join(f"  - {r}" for r in (a.get("reasons") or [])[:5])
    results_route = f"case/{case_id}"  # detail page with scores, not the documents view
    # The evidence behind the scores, and what still stands between this result and a decision.
    state = application_state(case)
    evidence = [f"{k.replace('_reasons', '').title()}: {r}" for k in ("medical_reasons", "financial_reasons", "fraud_reasons")
                for r in (a.get(k) or [])[:2]]
    return {
        "success": True,
        "state": state,
        "message": (
            f"Assessment for **{case.get('caseNumber')}**\n"
            f"- Medical: {a.get('medical_score')}/100\n"
            f"- Financial: {a.get('financial_score')}/100\n"
            f"- Fraud probability: {a.get('fraud_probability')}\n"
            f"- Composite: {a.get('composite_risk_score')}/100\n"
            f"- **Decision: {a.get('ai_decision')}**\n"
            + (f"\nReasons:\n{reasons}" if reasons else "")
            + ("\n\nEvidence:\n" + "\n".join(f"  - {e}" for e in evidence) if evidence else "")
            + ("\n\nBlocking a decision:\n" + "\n".join(f"  - {b}" for b in state["blockers"]) if state["blockers"] else "")
        ),
        "assessment": {
            "scores": a,
            "case_id": case_id,
            "ai_decision": a.get("ai_decision"),
            "reasons": a.get("reasons", []),
            "medical_reasons": a.get("medical_reasons", []),
            "financial_reasons": a.get("financial_reasons", []),
            "fraud_reasons": a.get("fraud_reasons", []),
        },
        "navigate": {"route": results_route, "entity_id": "", "highlight": False},
        "quick_actions": [{k: x[k] for k in ("label", "actionType", "payload")} for x in state["allowed_actions"][:3]]
        + [{"label": "View Full Results", "actionType": "navigate", "payload": results_route}],
    }


@handles("get_dashboard_stats")
async def _get_dashboard_stats(args: dict, ctx: Ctx) -> dict:
    cases_res = await ctx.client.get(ctx.tsvc("/cases"))
    cases_res.raise_for_status()
    cases = cases_res.json()

    by_status: dict[str, int] = {}
    for c in cases:
        by_status[c.get("caseStatus") or "Unknown"] = by_status.get(c.get("caseStatus") or "Unknown", 0) + 1

    try:
        cust_res = await ctx.client.get(ctx.tsvc("/customers"))
        cust_res.raise_for_status()
        customer_count = len(cust_res.json())
    except httpx.HTTPError:
        customer_count = 0

    breakdown = "\n".join(f"  - {k}: {v}" for k, v in sorted(by_status.items(), key=lambda kv: -kv[1]))
    return {
        "success": True,
        "message": f"**Platform snapshot**\n- Customers: {customer_count}\n- Cases: {len(cases)}\n{breakdown}",
        "stats": {"customers": customer_count, "cases": len(cases), "by_status": by_status},
        "quick_actions": [{"label": "Open Dashboard", "actionType": "navigate", "payload": build_route("dashboard")}],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Write — customers
# ═══════════════════════════════════════════════════════════════════════════

def _customer_payload(src: dict) -> dict:
    dob = src.get("date_of_birth") or src.get("dob")
    if dob and len(str(dob)) > 10:
        dob = str(dob)[:10]
    payload = {
        "first_name": src.get("first_name"),
        "last_name": src.get("last_name"),
        "cnic": src.get("cnic"),
        "date_of_birth": dob,
        "gender": _title_case(src.get("gender")),
        "occupation": src.get("occupation"),
        "declared_income": _as_float(src.get("declared_income")) or 0,
        "is_smoker": bool(src.get("is_smoker", False)),
        "height_cm": _as_float(src.get("height_cm")) or 170,
        "weight_kg": _as_float(src.get("weight_kg")) or 70,
        "details": {"contact": {"email": src["email"]}} if src.get("email") else {},
    }
    if src.get("assigned_agent_id"):
        payload["assigned_agent_id"] = src["assigned_agent_id"]
    # Who brought the customer in — picked at the start of intake, if at all.
    if src.get("acquisition_source_id"):
        payload["acquisition_source_id"] = src["acquisition_source_id"]
    return payload


async def _current_user(ctx: Ctx) -> dict:
    res = await ctx.client.get(f"{TENANT_SERVICE_URL}/auth/me")
    res.raise_for_status()
    return res.json()


async def _list_agent_users(ctx: Ctx) -> list[dict]:
    """All Agent-role users.

    /users/ only returns each user's role_id (a global, not tenant-scoped, FK
    into the roles table) — not a resolved role name — so the Agent role's id
    has to be looked up via /roles first.
    """
    roles_res = await ctx.client.get(f"{TENANT_SERVICE_URL}/roles")
    roles_res.raise_for_status()
    agent_role = next((r for r in roles_res.json() if r.get("name") == "Agent"), None)
    if not agent_role:
        return []

    # The directory, not the admin-only user list: any signed-in member may read it, and it lists active users only.
    users_res = await ctx.client.get(ctx.tsvc("/users/directory"))
    users_res.raise_for_status()
    return [u for u in users_res.json() if u.get("role_id") == agent_role["id"]]


async def _find_agent_user(ctx: Ctx, query: str) -> Optional[dict]:
    """Fuzzy-match a typed name/email against Agent-role users."""
    agents = await _list_agent_users(ctx)
    q = query.strip().lower()
    for u in agents:
        if (u.get("email") or "").lower() == q:
            return u
    for u in agents:
        if q in (u.get("full_name") or "").lower():
            return u
    return None


async def _agent_picker_result(ctx: Ctx, message: str) -> dict:
    """A dead-end text prompt ('please type an agent's name') is exactly the
    thing this codebase avoids — always resolve to the real Agent-role list
    as a searchable pick, whether nothing was given or what was given (typed,
    or invented by the model despite being told not to) didn't match."""
    agents = await _list_agent_users(ctx)
    if not agents:
        return {
            "success": False,
            "error": "There are no Agent-role users set up yet to assign this lead to. Add one first.",
        }
    return {
        "success": False,
        "message": message,
        "quick_actions": [{
            "label": "Agent",
            "actionType": "select",
            "payload": "{value}",
            "placeholder": "Choose an agent…",
            "options": [
                {"label": f"{u.get('full_name')} ({u.get('email')})", "value": u.get("full_name") or u.get("email")}
                for u in agents
            ],
        }],
    }


async def _resolve_lead_agent(args: dict, ctx: Ctx) -> tuple[Optional[dict], Optional[dict]]:
    """Who does this new lead/customer belong to?

    An Agent creating a lead is obviously its own agent — auto-attach them,
    no need to ask. Anyone else (Admin/Underwriter) doesn't have that implicit
    ownership, so the lead needs an explicit agent named; if they haven't
    given one (or named one that doesn't exist — including the model
    inventing a placeholder despite being told not to), offer the real list
    to pick from rather than leaving the lead unowned or dead-ending in text.

    Returns (agent, error_response). Normally exactly one is set; (None, None) means
    the lead is deliberately left unassigned (an Agent-type acquisition source with
    no login account).
    """
    role = (ctx.exec_ctx.role or "").strip().lower()
    if role == "agent":
        return await _current_user(ctx), None

    # The acquisition source picked at the start of intake was an Agent: that source
    # is the agent, so nothing is asked. Assign its login account when it has one
    # (looked up by id — a not-yet-signed-in invite is hidden from the agent
    # lists); otherwise leave the lead unassigned, as the Leads portal allows.
    if args.get("agent_id"):
        res = await ctx.client.get(ctx.tsvc(f"/users/{args['agent_id']}"))
        if res.status_code == 200:
            return res.json(), None
    if args.get("no_agent") and not (args.get("agent_name") or args.get("agent_email")):
        return None, None

    query = args.get("agent_name") or args.get("agent_email")
    if not query:
        return None, await _agent_picker_result(
            ctx, "Who is the agent associated with this lead/customer? Pick one, or search by name."
        )

    agent = await _find_agent_user(ctx, query)
    if not agent:
        return None, await _agent_picker_result(
            ctx, f"'{query}' isn't a real Agent on this tenant. Pick one, or search by name."
        )
    return agent, None


def is_placeholder_cnic(cnic: Optional[str]) -> bool:
    """A made-up number rather than anyone's real CNIC: all one digit (111…), the counting run 1234567890123 /
    12345-6789012-3 a model reaches for when told to "make something up", or its reverse."""
    digits = "".join(ch for ch in str(cnic or "") if ch.isdigit())
    if len(digits) != 13:
        return False
    ascending = "".join(str((int(digits[0]) + i) % 10) for i in range(13))
    descending = "".join(str((int(digits[0]) - i) % 10) for i in range(13))
    return len(set(digits)) == 1 or digits in (ascending, descending)


@handles("add_customer")
async def _add_customer(args: dict, ctx: Ctx) -> dict:
    agent, error = await _resolve_lead_agent(args, ctx)
    if error:
        return error

    if is_placeholder_cnic(args.get("cnic")):
        # Never register it (and never offer to "continue anyway"): the next attempt at the same number would only
        # hit the same customer. Demo data comes from quick_start_workflow, which generates a unique CNIC itself.
        raise ChoiceNeeded(
            f"CNIC '{args.get('cnic')}' is a placeholder, not a real CNIC, so I haven't registered anyone with it.",
            quick_actions=[
                {"label": "Generate a new demo customer", "actionType": "submit",
                 "payload": "Run quick_start_workflow with fresh random demo data"},
                {"label": "Fill the form instead", "actionType": "embed", "payload": "admin/leads?add=individual"},
            ],
        )

    payload = _customer_payload(args)
    payload["assigned_agent_id"] = agent.get("id") if agent else None
    try:
        res = await ctx.client.post(ctx.tsvc("/customers"), json=payload)
        res.raise_for_status()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 409:
            cnic = args.get("cnic")
            existing_res = await ctx.client.get(ctx.tsvc("/customers"))
            existing_res.raise_for_status()
            existing = _find_customer(existing_res.json(), cnic, None)
            route = build_route("admin/leads", cnic)
            raise ChoiceNeeded(
                f"CNIC '{cnic}' is already registered"
                + (f" to **{_full_name(existing)}**." if existing else "."),
                quick_actions=[
                    {"label": "Generate a new demo customer", "actionType": "submit",
                     "payload": "Run quick_start_workflow with fresh random demo data"},
                    {"label": "View Existing Customer", "actionType": "navigate", "payload": route},
                    {"label": "Search Customers", "actionType": "navigate", "payload": "admin/customers"},
                ],
            )
        raise
    data = res.json()
    name = f"{args.get('first_name')} {args.get('last_name')}".strip()
    cnic = args.get("cnic")
    route = build_route("admin/leads", cnic)
    return {
        "success": True,
        "customer_id": data.get("id"),
        "message": f"Customer **{name}** registered" + (f", assigned to agent **{agent.get('full_name')}**." if agent else "."),
        "last_action": _action("add_customer", "customer", cnic or data.get("id", ""), route, f"Customer {name} added"),
        "quick_actions": [
            {"label": "View Lead", "actionType": "navigate", "payload": route},
            {"label": "Create Application", "actionType": "submit", "payload": f"Create an underwriting case for CNIC {cnic}"},
        ],
    }


@handles("update_customer")
async def _update_customer(args: dict, ctx: Ctx) -> dict:
    res = await ctx.client.get(ctx.tsvc("/customers"))
    res.raise_for_status()
    customer = _find_customer(res.json(), args.get("cnic"), args.get("name"))
    if not customer:
        raise LookupError(f"No customer found for \"{args.get('name') or args.get('cnic')}\".")

    if args.get("send_to_draft"):
        detail_res = await ctx.client.get(ctx.tsvc(f"/customers/{customer['id']}"))
        detail_res.raise_for_status()
        detail = detail_res.json()
        details = dict(detail.get("details") or {})
        pending_plan = details.pop("pending_plan", None)
        if pending_plan:
            proposal_res = await ctx.client.post(ctx.tsvc(f"/customers/{customer['id']}/policies"), json=pending_plan)
            proposal_res.raise_for_status()
        payload = {"profile_status": "DRAFT"}
        if pending_plan:
            payload["details"] = details
        draft_res = await ctx.client.put(ctx.tsvc(f"/customers/{customer['id']}"), json=payload)
        draft_res.raise_for_status()
        name = _full_name(customer)
        return {"success": True, "sent_to_draft": True,
                "message": f"**{name}** has been sent to Proposals as a draft. Proposal generation may take a moment. No underwriting case was opened or advanced.",
                "last_action": _action("update_customer", "customer", customer.get("cnic", ""), "proposal", f"{name} sent to draft"),
                "navigate": {"route": "proposal", "entity_id": customer.get("cnic", ""), "highlight": True},
                "quick_actions": [{"label": "Open Proposals", "actionType": "navigate", "payload": "proposal"}]}

    updates = {k: v for k, v in {
        "occupation": args.get("occupation"),
        "declared_income": _as_float(args.get("declared_income")),
        "is_smoker": args.get("is_smoker"),
        "height_cm": _as_float(args.get("height_cm")),
        "weight_kg": _as_float(args.get("weight_kg")),
    }.items() if v is not None}
    if not updates:
        return {"success": False, "message": "Nothing to update — tell me which field to change."}

    merged = {**customer, **updates}
    put = await ctx.client.put(ctx.tsvc(f"/customers/{customer['id']}"), json=_customer_payload(merged))
    put.raise_for_status()

    name = _full_name(customer)
    route = build_route("admin/leads", customer.get("cnic"))
    return {
        "success": True,
        "message": f"Updated **{name}** — {', '.join(updates)}.",
        "last_action": _action("update_customer", "customer", customer.get("cnic", ""), route, f"{name} updated"),
        "quick_actions": [{"label": "View Lead", "actionType": "navigate", "payload": route}],
    }


@handles("delete_customer")
async def _delete_customer(args: dict, ctx: Ctx) -> dict:
    return {
        "success": False,
        "message": "You cannot delete a customer. We have to maintain records for future use and compliance.",
        "quick_actions": [{"label": "View Leads", "actionType": "navigate", "payload": "admin/leads"}],
    }


@handles("bulk_add_customers")
async def _bulk_add_customers(args: dict, ctx: Ctx) -> dict:
    raw = args.get("customers_json") or args.get("customers")
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]
        try:
            customers = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(f"That customer list isn't valid JSON: {exc}")
    else:
        customers = raw
    if not isinstance(customers, list):
        raise ValueError("Expected an array of customers.")

    ok, failed, first_error = 0, 0, None
    for c in customers:
        try:
            r = await ctx.client.post(ctx.tsvc("/customers"), json=_customer_payload(c))
            r.raise_for_status()
            ok += 1
        except httpx.HTTPError as exc:
            failed += 1
            first_error = first_error or str(exc)

    if ok == 0 and failed:
        raise ValueError(f"Every customer failed to import. First error: {first_error}")

    return {
        "success": True,
        "message": f"Imported **{ok}** customer(s)" + (f", {failed} failed." if failed else "."),
        "last_action": _action("bulk_add_customers", "customer", "", "admin/leads", f"{ok} customers added"),
        "quick_actions": [{"label": "View Leads", "actionType": "navigate", "payload": "admin/leads"}],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Write — users, organizations, families
# ═══════════════════════════════════════════════════════════════════════════

@handles("list_roles")
async def _list_roles(args: dict, ctx: Ctx) -> dict:
    """Not model-facing — exists so permission_gate can offer the real role
    list as chips before add_user, instead of a free-text 'what role?'."""
    res = await ctx.client.get(f"{TENANT_SERVICE_URL}/roles")
    res.raise_for_status()
    return {"success": True, "roles": res.json()}


_SOURCE_TYPE_LABELS = {
    "AGENT": "Agent", "BROKER": "Broker", "BANCASSURANCE": "Bancassurance",
    "CORPORATE_AGENT": "Corporate Agent", "DIRECT": "Walk-in", "DIGITAL": "Digital",
}


def _source_type_label(value: Any) -> str:
    value = str(value or "")
    return _SOURCE_TYPE_LABELS.get(value, value.replace("_", " ").title() or "—")


async def _fetch_acquisition_sources(ctx: Ctx) -> list[dict] | None:
    """Raw rows from the Admin-only endpoint, or None when this role can't read it."""
    try:
        res = await ctx.client.get(ctx.tsvc("/acquisition-sources"))
        res.raise_for_status()
    except httpx.HTTPError:
        return None
    return res.json()


@handles("list_active_acquisition_sources")
async def _list_active_acquisition_sources(args: dict, ctx: Ctx) -> dict:
    """Not model-facing — exists so permission_gate can ask where a new customer
    came from before anything else. Returns every active source (the gate groups
    them by type). For any role that can't read the endpoint, return no sources
    so the question is simply skipped."""
    rows = await _fetch_acquisition_sources(ctx) or []
    return {
        "success": True,
        "sources": [
            {"id": str(s.get("id")), "name": s.get("name"), "code": s.get("code"), "type": s.get("source_type"),
             "user_id": str(s["user_id"]) if s.get("user_id") else None}
            for s in rows
            if s.get("is_active", True)
        ],
    }


@handles("list_acquisition_sources")
async def _list_acquisition_sources(args: dict, ctx: Ctx) -> dict:
    rows = await _fetch_acquisition_sources(ctx)
    if rows is None:
        return {"success": False, "message": "Acquisition sources are visible to Admins only."}
    status = args.get("status") or "active"
    if status != "all":
        rows = [r for r in rows if bool(r.get("is_active", True)) == (status == "active")]
    if args.get("source_type"):
        rows = [r for r in rows if r.get("source_type") == args["source_type"]]
    if args.get("search"):
        rows = [r for r in rows if _matches(r, args["search"],
                ("name", "code", "partner_name", "contact_person", "contact_email", "contact_phone", "city"))]
    total = len(rows)
    limit = max(1, min(50, int(args.get("limit") or 20)))
    offset = max(0, int(args.get("offset") or 0))
    shown = [{"id": str(r.get("id")), "code": r.get("code"), "name": r.get("name"),
              "type_label": _source_type_label(r.get("source_type")), "partner_name": r.get("partner_name"),
              "city": r.get("city"), "customer_count": r.get("customer_count", 0),
              "status_label": "Active" if r.get("is_active", True) else "Inactive"}
             for r in rows[offset:offset + limit]]

    def cell(value: Any) -> str:
        return str(value if value is not None and value != "" else "—").replace("\\", "\\\\").replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    table = ["| Code | Name | Type | Partner | City | Customers | Status |",
             "| --- | --- | --- | --- | --- | ---: | --- |"]
    for row in shown:
        values = (row["code"], row["name"], row["type_label"], row["partner_name"],
                  row["city"], row["customer_count"], row["status_label"])
        table.append("| " + " | ".join(cell(value) for value in values) + " |")
    noun = {"active": "active ", "inactive": "inactive "}.get(status, "")
    message = f"{total} {noun}acquisition source(s) match."
    if shown:
        message += f" Showing {offset + 1}–{offset + len(shown)}:\n\n" + "\n".join(table)
        if offset + len(shown) < total:
            message += f"\n\n{total - offset - len(shown)} more — ask for the next page or narrow with a search or type."
    elif total:
        message += " No sources on this page; use a smaller offset."
    return {
        "success": True, "message": message, "sources": shown, "total": total,
        "offset": offset, "has_more": offset + len(shown) < total,
        "quick_actions": [{"label": "Open Acquisition Sources", "actionType": "navigate",
                           "payload": "admin/acquisition-sources"}],
    }


@handles("list_agent_users")
async def _list_agents(args: dict, ctx: Ctx) -> dict:
    """Not model-facing — exists so permission_gate can ask who owns a new
    customer up front (right after 'add a customer'), instead of only when the
    create tool itself runs several steps later."""
    agents = await _list_agent_users(ctx)
    return {
        "success": True,
        "agents": [{"name": u.get("full_name"), "email": u.get("email")} for u in agents],
    }


@handles("add_user")
async def _add_user(args: dict, ctx: Ctx) -> dict:
    roles = _assignable_roles(await _roles(ctx), ctx)
    role = _role_named(roles, args.get("role_name") or "")
    if not role:
        raise ChoiceNeeded(
            f"\"{args.get('role_name')}\" isn't a role I can give. Which role should {args.get('full_name') or 'they'} have?",
            quick_actions=[
                {"label": r["name"], "actionType": "submit",
                 "payload": f"Add user {args.get('full_name', '')} ({args.get('email', '')}) with role {r['name']}"}
                for r in roles
            ],
        )

    res = await ctx.client.post(
        ctx.tsvc("/users/"),
        json={"full_name": args["full_name"].strip(), "email": args["email"].strip(), "role_id": role["id"]},
    )
    if refused := _api_refusal(res, "Could not add the user."):
        return refused
    data = res.json()
    route = build_route("admin/users", data["id"])
    return {
        "success": True,
        "user_id": data["id"],
        "message": f"**{data.get('full_name')}** added as **{role['name']}**. Their username and a temporary password "
                   f"have been emailed to {data.get('email')}.",
        "last_action": _action("add_user", "user", data["id"], route, f"User {data.get('full_name')} added"),
        "quick_actions": [{"label": "View User", "actionType": "navigate", "payload": route}],
    }


@handles("update_user_role")
async def _update_user_role(args: dict, ctx: Ctx) -> dict:
    user = await _pick_user_for(ctx, args.get("user") or "", "update")
    roles = _assignable_roles(await _roles(ctx), ctx)
    role = _role_named(roles, args.get("role_name") or "")
    if not role:
        raise ChoiceNeeded(f"Which role should {user.get('full_name')} have?", quick_actions=[
            {"label": r["name"], "actionType": "submit", "payload": f"Change the role of {user.get('email')} to {r['name']}"}
            for r in roles if r["id"] != user.get("role_id")])
    if role["id"] == user.get("role_id"):
        return {"success": True, "message": f"**{user.get('full_name')}** is already **{role['name']}**."}
    res = await ctx.client.patch(ctx.tsvc(f"/users/{user['id']}"), json={"role_id": role["id"]})
    if refused := _api_refusal(res, "Could not change the role."):
        return refused
    route = build_route("admin/users", user["id"])
    return {
        "success": True,
        "message": f"**{user.get('full_name')}** is now **{role['name']}** (was {user.get('role_name')}). "
                   "The new permissions apply from their next sign-in.",
        "last_action": _action("update_user_role", "user", user["id"], route, f"{user.get('full_name')} → {role['name']}"),
        "quick_actions": [{"label": "View User", "actionType": "navigate", "payload": route}],
    }


@handles("set_user_active")
async def _set_user_active(args: dict, ctx: Ctx) -> dict:
    active = bool(args.get("active"))
    user = await _pick_user_for(ctx, args.get("user") or "", "reactivate" if active else "deactivate")
    if bool(user.get("is_active")) == active:
        return {"success": True, "message": f"**{user.get('full_name')}** is already {'active' if active else 'inactive'}."}
    res = await ctx.client.patch(ctx.tsvc(f"/users/{user['id']}"), json={"is_active": active})
    if refused := _api_refusal(res, "Could not update the user."):
        return refused
    route = build_route("admin/users", user["id"])
    message = (f"**{user.get('full_name')}** is active again and can sign in." if active else
               f"**{user.get('full_name')}** is deactivated: they can no longer sign in, and their history stays intact. "
               "You can reactivate them at any time.")
    return {
        "success": True,
        "message": message,
        "last_action": _action("set_user_active", "user", user["id"], route,
                               f"{user.get('full_name')} {'reactivated' if active else 'deactivated'}"),
        "quick_actions": [{"label": "View User", "actionType": "navigate", "payload": route}],
    }


@handles("delete_user")
async def _delete_user(args: dict, ctx: Ctx) -> dict:
    user = await _pick_user_for(ctx, args.get("email") or args.get("full_name") or "", "remove")
    res = await ctx.client.delete(ctx.tsvc(f"/users/{user['id']}"))
    if refused := _api_refusal(res, "Could not remove the user."):
        return refused
    return {
        "success": True,
        "message": f"Removed **{user.get('full_name')}** ({user.get('role_name')}). They can no longer sign in.",
        "quick_actions": [{"label": "View Users", "actionType": "navigate", "payload": "admin/users"}],
    }


@handles("add_organization")
async def _add_organization(args: dict, ctx: Ctx) -> dict:
    agent, error = await _resolve_lead_agent(args, ctx)
    if error:
        return error

    if args.get("use_demo_data"):
        from group_tools import create_demo_corporate   # late: group_tools imports this module
        return await create_demo_corporate(ctx, agent)
    if not (args.get("name") or "").strip():
        return {"success": False, "error": "What is the company's name?"}

    res = await ctx.client.post(ctx.tsvc("/organizations"), json={
        "name": args["name"],
        "contact_person": args.get("contact_person"),
        "contact_email": args.get("contact_email"),
        "contact_phone": args.get("contact_phone"),
        "assigned_agent_id": agent.get("id") if agent else None,
        "acquisition_source_id": args.get("acquisition_source_id"),
    })
    res.raise_for_status()
    data = res.json()
    route = build_route("admin/organizations", data["id"])
    return {
        "success": True,
        "organization_id": data["id"],
        "message": f"Organization **{args['name']}** created" + (f", assigned to agent **{agent.get('full_name')}**." if agent else "."),
        "last_action": _action("add_organization", "organization", data["id"], route, f"Organization {args['name']} added"),
        "quick_actions": [
            # The group tools are admin-only (permission.GROUP_TOOLS), so only offer them to those roles.
            *([{"label": "Start group scheme", "actionType": "submit", "payload": f"Start a group scheme for {args['name']}"}]
              if (ctx.exec_ctx.role or "") in ("Admin", "SuperAdmin") else []),
            {"label": "View Organization", "actionType": "navigate", "payload": route},
        ],
    }


@handles("prepare_family_insurance")
async def _prepare_family_insurance(args: dict, ctx: Ctx) -> dict:
    from uuid import UUID
    customer_id = str(UUID(args["customer_id"]))
    response = await ctx.client.get(ctx.tsvc(f"/customers/{customer_id}"))
    response.raise_for_status()
    customer = response.json()
    if customer.get("organization_id"):
        return {"success": False, "error": "This customer belongs to a corporate roster. Open their existing organization instead of converting them to a family."}
    if customer.get("family_group_id"):
        return {"success": True, "message": "This customer already belongs to a family. Continue the existing family without creating another.", "quick_actions": [{"label": "Open existing family", "actionType": "embed", "payload": "admin/families/" + str(customer["family_group_id"])}]}
    if not customer.get("cnic"):
        return {"success": False, "error": "Complete the customer's CNIC before reusing them as a family member."}
    return {"success": True, "message": "We can continue with family insurance using the existing customer as the head. Their individual proposal stays unchanged. Review family cover and add the other members before submitting.", "quick_actions": [{"label": "Review family insurance", "actionType": "embed", "payload": f"admin/leads?add=family&head={customer_id}"}]}


@handles("add_family_group")
async def _add_family_group(args: dict, ctx: Ctx) -> dict:
    agent, error = await _resolve_lead_agent(args, ctx)
    if error:
        return error

    name = args.get("name")
    members = args.get("members")
    if args.get("use_demo_data") and not members:
        name, members = _demo_family_group()
    fake = [m.get("cnic") for m in (members or []) if is_placeholder_cnic(m.get("cnic"))]
    if fake:
        return {"success": False, "error": f"CNIC {fake[0]} is a placeholder, not a real CNIC, so no family was created. "
                                           "Give the members' real CNICs, or use demo data to have unique ones generated."}

    res = await ctx.client.post(ctx.tsvc("/families"), json={
        "name": name,
        "contact_person": args.get("contact_person"),
        "contact_email": args.get("contact_email"),
        "contact_phone": args.get("contact_phone"),
        "household_declared_income": _as_float(args.get("household_declared_income")),
        "assigned_agent_id": agent.get("id") if agent else None,
        "acquisition_source_id": args.get("acquisition_source_id"),
    })
    res.raise_for_status()
    family_id = res.json()["id"]
    message = f"Family group **{name}** created" + (f", assigned to agent **{agent.get('full_name')}**." if agent else ".")

    enrolled_members = None
    case_numbers: list[str] = []
    member_cases: list[dict] = []
    family_policy_id = None
    if members:
        fp = await ctx.client.post(
            ctx.tsvc(f"/families/{family_id}/floater-policies"),
            json={"total_sum_insured": 5_000_000, "term_years": 1, "effective_date": date.today().isoformat()},
        )
        fp.raise_for_status()
        family_policy_id = fp.json()["id"]
        confirm = await ctx.client.post(
            ctx.tsvc(f"/families/{family_id}/floater-policies/{family_policy_id}/members/confirm"),
            json={"members": members},
        )
        confirm.raise_for_status()
        message += f" Enrolled {len(members)} member(s)."
        enrolled_members = members
        outcomes = confirm.json().get("members", [])
        nominees = confirm.json().get("nominees", [])
        case_numbers = [m["case_number"] for m in outcomes if m.get("case_number")]
        # Only the head and an insured spouse have underwriting cases; outcomes come back in the order they were sent.
        insured = [m for m in members if m.get("relationship") == "Self" or m.get("is_insured") is not False]
        member_cases = [
            {"case_id": o.get("case_id"), "case_number": o.get("case_number"),
             "name": m.get("name") or "Member", "relationship": m.get("relationship") or ""}
            for o, m in zip(outcomes, insured) if o.get("case_number") and o.get("case_id")
        ]

        def _line(m: dict) -> str:
            role = ("insured (head)" if m.get("relationship") == "Self"
                    else "fully insured" if m.get("is_insured") is not False else "nominee")
            share = next((n for n in nominees if n.get("name") == m.get("name")), None)
            tail = f" — {share['share_pct']:g}% of the death benefit" + (f" (PKR {share['amount']:,.0f})" if share.get("amount") else "") if share else ""
            return f"- **{m.get('name', 'Member')}** — {m.get('relationship', '')}, {role}{tail}"

        message += "\n\n" + "\n".join(_line(m) for m in members)

        if case_numbers:
            # Same order as an individual customer: the proposal (Draft → Submitted →
            # Under Review → Send to Underwriting) comes first, and only then pre-underwriting.
            # The browser runs those steps (see proposal_journey) — the model must not narrate them.
            message += (
                "\n\nThe family proposal is created as a **Draft**. The proposal steps appear automatically "
                "below — do NOT describe or list next steps yourself, just acknowledge in one short sentence."
            )

    route = build_route("admin/families", family_id)
    quick_actions = [{"label": "View Family", "actionType": "navigate", "payload": route}]
    result = {
        "success": True,
        "family_group_id": family_id,
        "message": message,
        "last_action": _action("add_family_group", "family", family_id, route, f"Family {name} added"),
        "quick_actions": quick_actions,
    }
    if enrolled_members is not None:
        result["family_members"] = enrolled_members
    if case_numbers:
        # `customer_id` stays empty: the browser finds a family's proposal by its family group.
        result["proposal_journey"] = {"customer_id": "", "name": name, "family_group_id": family_id, "family_policy_id": family_policy_id, "case_numbers": case_numbers, "cases": member_cases}
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Write — cases & policies
# ═══════════════════════════════════════════════════════════════════════════

@handles("create_case")
async def _create_case(args: dict, ctx: Ctx) -> dict:
    cust_res = await ctx.client.get(ctx.tsvc("/customers"))
    cust_res.raise_for_status()
    customer = _find_customer(cust_res.json(), args.get("cnic"), args.get("applicant_name"))
    if not customer:
        raise LookupError(
            f"No customer found for \"{args.get('applicant_name') or args.get('cnic')}\". Register them first."
        )

    # create_proposal opens the case with the proposal, so a later "open the case" must not make a second one.
    cases_res = await ctx.client.get(ctx.tsvc("/cases"))
    cases_res.raise_for_status()
    existing = next((c for c in cases_res.json() if _same_cnic(c.get("customer_cnic"), customer.get("cnic"))
                     and c.get("caseStatus") not in _CLOSED_CASE_STATUSES), None)
    # The next step depends on whether the proposal already exists: offering "Create Proposal" after one was made
    # sent users round in a circle. A new case is also linked to that proposal.
    pol_res = await ctx.client.get(ctx.tsvc(f"/customers/{customer['id']}/policies"))
    pol_res.raise_for_status()
    open_proposals = sorted((p for p in pol_res.json()
                             if p.get("status") in _OPEN_PROPOSAL_STATUSES), key=_created_key, reverse=True)
    has_proposal = bool(open_proposals)
    if not existing and (args.get("case_type") or "Underwriting") == "Underwriting":
        await _require_underwriting_proposal(customer, ctx, open_proposals[0] if open_proposals else None)
    if existing:
        data, opened = existing, False
    else:
        res = await ctx.client.post(ctx.tsvc("/cases"), json={
            "customer_id": customer["id"],
            "caseType": args.get("case_type") or "Underwriting",
            "priorityLevel": args.get("priority_level") or "Normal",
            "sourceChannel": "Online",
            **({"policy_id": open_proposals[0].get("id")} if open_proposals else {}),
        })
        res.raise_for_status()
        data, opened = res.json(), True
    case_id = _case_id(data)
    case_no = data.get("caseNumber") or case_id
    route = build_route("cases", case_id)
    assign = await _assignment_chips(case_id, case_no, ctx) if has_proposal else []
    next_step = (
        {"label": "1. Generate E-App Link (Gate 1)", "actionType": "submit",
         "payload": f"Generate e-application link for CNIC {customer.get('cnic')}"}
        if has_proposal else
        {"label": "Create Proposal", "actionType": "submit",
         "payload": f"Create a proposal for CNIC {customer.get('cnic')}"}
    )
    return {
        "success": True,
        "case_id": case_id,
        **({} if opened else {"skipped": True, "result": {"status": "skipped", "reason": "open_case_exists"}}),
        "message": (f"Case **{case_no}** opened for {_full_name(customer)}." if opened else
                    f"{_full_name(customer)} already has an open case, **{case_no}** — no new case was opened.")
                   + ("\n\n" + _ASSIGN_FIRST.format(who=_underwriters_named(assign)) if assign else ""),
        "last_action": _action("create_case", "case", case_id, route,
                               f"Case {case_no} created" if opened else f"Case {case_no}"),
        # Show the case inline in the chat panel straight away; the proposal then appears in the same view.
        "navigate": {"route": f"case/{case_id}", "entity_id": case_id, "highlight": False, "embed": True},
        "quick_actions": [*(assign or [next_step]), {"label": "View Application", "actionType": "embed", "payload": f"case/{case_id}"}],
    }


@handles("update_case_status")
async def _update_case_status(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)
    current, target = case.get("caseStatus") or "New", args["new_status"]
    if current == target:
        return {"success": True, "skipped": True, "result": {"status": "skipped", "reason": "unchanged"},
                "message": f"**{case.get('caseNumber')}** is already **{target}** — nothing changed."}
    problem = transition_problem(current, target)
    if problem:
        return {"success": False, "error_code": "illegal_transition", "retryable": False, "error": problem}
    if target == "Approved":
        blockers = approval_blockers(case)
        if blockers:
            return {"success": False, "error_code": "blocked", "retryable": False,
                    "error": f"**{case.get('caseNumber')}** can't be approved yet: {'; '.join(blockers)}.",
                    "quick_actions": [{k: a[k] for k in ("label", "actionType", "payload")}
                                      for a in application_state(case)["allowed_actions"][:2]]}
    res = await ctx.client.patch(ctx.tsvc(f"/cases/{case_id}/status"), json={"status": args["new_status"]})
    res.raise_for_status()

    if args.get("notes"):
        try:
            await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/comments"), json={
                "commentText": args["notes"], "commentType": "Internal", "visibilityLevel": "Team",
            })
        except httpx.HTTPError:
            pass  # the status change is what matters; a failed note isn't worth failing the call

    route = build_route("cases", case_id)
    status = args["new_status"]
    # "embed", not "navigate" — this fires straight out of the underwriting
    # decision flow (Approve/Reject), so it should stay inline in the chat
    # like the rest of that flow rather than popping a new tab.
    view_case = {"label": "View Application", "actionType": "embed", "payload": f"case/{case_id}"}
    follow_up = {
        "Under Review": [
            {"label": "Approve", "actionType": "submit", "payload": f"Approve case {case.get('caseNumber')}"},
            {"label": "Reject", "actionType": "submit", "payload": f"Reject case {case.get('caseNumber')}"},
            view_case,
        ],
        "Approved": [
            {"label": "Close Case", "actionType": "submit", "payload": f"Close case {case.get('caseNumber')}"},
            view_case,
        ],
        "Rejected": [
            {"label": "Close Case", "actionType": "submit", "payload": f"Close case {case.get('caseNumber')}"},
            view_case,
        ],
    }.get(status, [view_case])

    return {
        "success": True,
        "message": f"**{case.get('caseNumber')}** moved to **{status}**.",
        "last_action": _action("update_case_status", "case", case_id, route, f"{case.get('caseNumber')} → {status}"),
        "quick_actions": follow_up,
    }


@handles("assign_case")
async def _assign_case(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)

    users_res = await ctx.client.get(ctx.tsvc("/users/directory"))  # active users; Underwriters assign cases too
    users_res.raise_for_status()
    needle = args.get("assigned_user_name") or ""
    user = next((u for u in users_res.json() if _matches(u, needle, ("full_name", "email"))), None)
    if not user:
        raise LookupError(f'No user named "{needle}". Try list_users to see who is available.')

    res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/assignments"), json={
        "assignedToUserld": user["id"],
        "assignedRole": args.get("assigned_role") or "Underwriter",
    })
    res.raise_for_status()

    route = build_route("cases", case_id)
    return {
        "success": True,
        "message": f"**{case.get('caseNumber')}** assigned to **{user.get('full_name')}**.",
        "last_action": _action("assign_case", "case", case_id, route, f"Assigned to {user.get('full_name')}"),
        "quick_actions": [
            {"label": "View Application", "actionType": "embed", "payload": f"case/{case_id}"},
            {"label": "Start Work", "actionType": "submit",
             "payload": f"Move case {case.get('caseNumber')} to InProgress"},
        ],
    }


@handles("add_case_comment")
async def _add_case_comment(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)
    res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/comments"), json={
        "commentText": args["comment_text"],
        "commentType": args.get("comment_type") or "Internal",
        "visibilityLevel": "Team",
    })
    res.raise_for_status()
    route = build_route("cases", case_id)
    return {
        "success": True,
        "message": f"Note added to **{case.get('caseNumber')}**.",
        "last_action": _action("add_case_comment", "case", case_id, route, "Comment added"),
        "quick_actions": [{"label": "View Application", "actionType": "embed", "payload": f"case/{case_id}"}],
    }


@handles("delete_case")
async def _delete_case(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    res = await ctx.client.delete(ctx.tsvc(f"/cases/{_case_id(case)}"))
    res.raise_for_status()
    return {
        "success": True,
        "message": f"Deleted case **{case.get('caseNumber')}** and its history.",
        "quick_actions": [{"label": "View Applications", "actionType": "navigate", "payload": "cases"}],
    }


_OPEN_PROPOSAL_STATUSES = {"Draft", "Quoted", "Proposed", "UnderReview", "InformationRequested",
                           "Approved", "AcceptedWithLoadings", "PendingPayment"}


@handles("get_proposal_customer_context")
async def proposal_customer_context(args: dict, ctx: Ctx) -> dict:
    """Fresh, unambiguous identity and existing plan selection before asking for a plan."""
    response = await ctx.client.get(ctx.tsvc("/customers"))
    response.raise_for_status()
    rows = response.json()
    cnic = args.get("cnic")
    name = (args.get("applicant_name") or args.get("customer_name") or "").strip()
    if cnic:
        matches = [c for c in rows if c.get("cnic") == cnic]
    else:
        exact = [c for c in rows if _full_name(c).casefold() == name.casefold()] if name else []
        matches = exact or [c for c in rows if name and _matches(c, name, ("name", "first_name", "last_name"))]
    if len(matches) != 1:
        return {"success": False, "message": "Select the customer before creating a proposal." if matches else "No matching customer found. Provide their CNIC.",
                "quick_actions": [{"label": f"{_full_name(c)} ({c.get('cnic')})", "actionType": "submit",
                                   "payload": f"Create proposal for CNIC {c.get('cnic')}"} for c in matches]}
    customer = matches[0]
    detail = await ctx.client.get(ctx.tsvc(f"/customers/{customer['id']}"))
    detail.raise_for_status()
    policies = await ctx.client.get(ctx.tsvc(f"/customers/{customer['id']}/policies"))
    policies.raise_for_status()
    return {"success": True, "customer": detail.json(), "policies": policies.json()}


@handles("create_proposal")
async def _create_proposal(args: dict, ctx: Ctx) -> dict:
    context = await proposal_customer_context(args, ctx)
    if not context["success"]:
        return context
    customer = context["customer"]

    # Re-read the customer's proposals first: a second click, a retried request, or a "switch to plan X"
    # must not open a second proposal next to one that is still in flight — of the same product or another.
    product = args.get("product_name") or "Term Life Plus"
    existing_res = await ctx.client.get(ctx.tsvc(f"/customers/{customer['id']}/policies"))
    existing_res.raise_for_status()
    open_proposals = [p for p in existing_res.json() if p.get("status") in _OPEN_PROPOSAL_STATUSES]
    if open_proposals and not args.get("additional_proposal"):
        p = sorted(open_proposals, key=_created_key, reverse=True)[0]
        open_product = p.get("product_name") or product
        switch_note = ("" if open_product == product else
                       f" Creating a **{product}** proposal would leave this customer with two plans; to switch plans, "
                       f"use **Change Plan** on the underwriting case, or withdraw the **{open_product}** proposal first.")
        return {
            "success": True, "skipped": True,
            "result": {"status": "skipped", "reason": "open_proposal_exists"},
            "entity": {"type": "proposal", "id": p.get("id"), "tenant_id": ctx.tenant_id,
                       "label": f"{_full_name(customer)} — {open_product}", "customer_id": customer["id"]},
            "message": f"**{_full_name(customer)}** already has an open **{open_product}** proposal "
                       f"({_readable_label(p.get('status'))}). Nothing new was created.{switch_note}",
            "quick_actions": [
                {"label": "Check Application Stage", "actionType": "submit",
                 "payload": f"What stage is the application for CNIC {customer.get('cnic')}?"},
                {"label": "Create Another Anyway", "actionType": "submit",
                 "payload": f"Create an additional {product} proposal for CNIC {customer.get('cnic')} (additional_proposal true)"},
            ],
        }

    coverage = _as_float(args.get("coverage_amount")) or 5_000_000
    res = await ctx.client.post(ctx.tsvc(f"/customers/{customer['id']}/policies"), json={
        "product_name": args.get("product_name") or "Term Life Plus",
        "insurance_type": args.get("insurance_type") or "TERM_LIFE",
        "coverage_amount": coverage,
        "term_years": int(args.get("term_years") or 10),
    })
    res.raise_for_status()
    data = res.json()

    # The lead's plan chosen on the form (details.pending_plan) is now this proposal. Clear it, or the form's
    # Send to Proposals still shows that old plan and later turns it into a second proposal.
    details = dict(customer.get("details") or {})
    replaced = details.pop("pending_plan", None)
    if replaced is not None:
        cleared = await ctx.client.put(ctx.tsvc(f"/customers/{customer['id']}"), json={"details": details})
        cleared.raise_for_status()
    replaced_name = (replaced or {}).get("product_name")
    replaced_line = (f"It replaces the previously selected **{replaced_name}** plan.\n\n"
                     if replaced_name and replaced_name != product else "")

    route = build_route("admin/leads", customer.get("cnic"))

    return {
        "success": True, "policy_id": data.get("id"),
        "message": (f"Draft proposal created for **{_full_name(customer)}** — "
                    f"{data.get('product_name') or product}, PKR {coverage:,.0f}. {replaced_line}"
                    "Submit and review the proposal, then collect the initial premium before sending an individual application to underwriting."),
        "last_action": _action("create_proposal", "proposal", data.get("id"), "proposal", "Draft proposal created"),
        "proposal_journey": {"customer_id": customer["id"], "name": _full_name(customer)},
        "quick_actions": [{"label": "Open Proposals", "actionType": "navigate", "payload": "proposal"},
                          {"label": "Check Application Stage", "actionType": "submit",
                           "payload": f"What stage is the application for CNIC {customer.get('cnic')}?"}],
    }


def _past_underwriting(case: dict, policy: dict) -> Optional[dict]:
    """A case whose policy is already issued — or whose approval is already recorded — doesn't go through the risk
    assessment again; this says where it stands and what comes next. None when underwriting is still open."""
    no = case.get("caseNumber")
    pstatus = str(policy.get("status") or "").replace(" ", "").lower()
    cstatus = str(case.get("caseStatus") or "")
    if pstatus == "active":
        return {"message": f"✅ Case **{no}** is already done — the policy is issued and **Active**. There is nothing left to assess.",
                "quick_actions": [{"label": "View active policy", "actionType": "submit", "payload": f"Show me the active policy status for case {no}"}]}
    if pstatus == "pendingpayment":
        return {"message": f"Case **{no}** is already past underwriting — the policy is issued and is **waiting for the first payment**.",
                "quick_actions": [{"label": "Confirm payment", "actionType": "submit", "payload": f"Confirm payment for case {no}"}]}
    if cstatus in ("Approved", "Closed") and pstatus in ("approved", "acceptedwithloadings"):
        return {"message": f"Case **{no}** is already **approved** — the underwriting decision is recorded. The next step is to issue the policy.",
                "quick_actions": [{"label": "Yes — Issue Policy", "actionType": "submit", "payload": f"Run pre-issuance verification and issue the policy for case {no}"}]}
    return None


@handles("run_risk_assessment")
async def _run_risk_assessment(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)

    detail_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    detail_res.raise_for_status()
    detail = detail_res.json()
    customer, policy = detail.get("customer"), detail.get("policy")
    checklist = detail.get("document_checklist") or {}
    latest = detail.get("latest_assessment")
    pre_status = detail.get("pre_underwriting_status") or {}

    if not customer:
        raise LookupError("That case has no applicant attached.")

    if not policy:
        return {
            "success": False,
            "message": "This case has no proposal yet, so there's nothing to assess.",
            "quick_actions": [{
                "label": "Create Proposal", "actionType": "submit",
                "payload": f"Create a Term Life proposal for CNIC {case.get('customer_cnic') or args.get('cnic')}",
            }],
        }

    # The case is past underwriting altogether: say where it stands rather than assessing (or holding) it again.
    done = _past_underwriting(case, policy)
    if done and not args.get("force_rerun"):
        return {"success": True, "message": done["message"], "quick_actions": done["quick_actions"]}

    # If risk assessment was already completed in the portal/DB and no explicit re-run was requested
    if latest and latest.get("ai_decision") and not args.get("force_rerun"):
        decision = latest.get("ai_decision")
        results_route = f"case/{case_id}"
        pending_decision = (case.get("caseStatus") or "") not in ("Approved", "Rejected", "Closed")
        summary = (
            f"Risk assessment for case **{case.get('caseNumber')}** has already been completed!\n"
            f"- Medical Score: {latest.get('medical_score') if latest.get('medical_score') is not None else '—'}/100\n"
            f"- Financial Score: {latest.get('financial_score') if latest.get('financial_score') is not None else '—'}/100\n"
            f"- Fraud Risk: {latest.get('fraud_probability') if latest.get('fraud_probability') is not None else '—'}\n"
            f"- **Decision: {decision}**"
            + ("\n\nWould you like to **proceed** with these results, or **decline**?" if pending_decision else "")
        )
        return {
            "success": True,
            "message": summary,
            "assessment": {
                "scores": {
                    "medical_score": latest.get("medical_score"),
                    "financial_score": latest.get("financial_score"),
                    "fraud_probability": latest.get("fraud_probability"),
                    "composite_risk_score": latest.get("composite_risk_score"),
                    "reasons": latest.get("reasons") or [],
                },
                "ai_decision": decision,
                "case_id": case_id,
                "reasons": latest.get("reasons") or [],
                "medical_reasons": latest.get("medical_reasons") or [],
                "financial_reasons": latest.get("financial_reasons") or [],
                "fraud_reasons": latest.get("fraud_reasons") or [],
            },
            "last_action": {
                "toolName": "run_risk_assessment",
                "entityType": "case",
                "entityId": case_id,
                "route": results_route,
                "label": "Risk assessment complete"
            },
            "quick_actions": (
                [
                    {"label": "Proceed", "actionType": "submit",
                     "payload": f"Approve case {case.get('caseNumber')} based on the risk assessment results"},
                    {"label": "Decline", "actionType": "submit",
                     "payload": f"Reject case {case.get('caseNumber')} based on the risk assessment results"},
                    {"label": "View Results", "actionType": "embed", "payload": results_route},
                ] if pending_decision else [
                    {"label": "View Results", "actionType": "embed", "payload": results_route},
                    {"label": "Download Report", "actionType": "download", "payload": case_id},
                ]
            )
        }

    # A resumed/retried final compilation uses the same four specialist inputs as
    # the initial compile. Never send completed specialists back through legacy gates.
    specialist_ready = False
    if uses_specialist_reviews(case):
        from specialist_review_tools import _compile_state
        compile_state = await _compile_state(case, ctx)
        specialist_ready = compile_state["ready"]
        if not specialist_ready:
            missing_inputs = [f"{name} ({status})" for name, done, status, _ in compile_state["inputs"] if not done]
            return {"success": False, "message": "Final underwriting is waiting on: " + ", ".join(missing_inputs),
                    "quick_actions": [{"label": "Check specialist reviews", "actionType": "submit", "payload": f"Show specialist reviews for case {case.get('caseNumber')}"}]}

    # Pre-Underwriting 6-Gate Clearance Guard
    if pre_status and not pre_status.get("is_ready") and not specialist_ready and not args.get("bypass_gates"):
        pending_gates = []
        next_action = None

        if pre_status.get("e_application") != "Verified":
            pending_gates.append(f"Gate 1: E-Application ({pre_status.get('e_application', 'NotStarted')})")
            if not next_action:
                next_action = {"label": "1. Generate E-App Link (Gate 1)", "actionType": "submit",
                               "payload": f"Generate e-application link for case {case.get('caseNumber')}"}
        if pre_status.get("acr") not in ("Submitted", "Waived"):
            pending_gates.append(f"Gate 2: Agent Confidential Report ({pre_status.get('acr', 'NotStarted')})")
            if not next_action:
                next_action = {"label": "2. Submit ACR (Gate 2)", "actionType": "submit",
                               "payload": f"Submit agent confidential report for case {case.get('caseNumber')}"}
        if pre_status.get("compliance") not in ("Passed", "Cleared"):
            pending_gates.append(f"Gate 3: Compliance / PEP Screening ({pre_status.get('compliance', 'NotRun')})")
            if not next_action:
                next_action = {"label": "3. Compliance Screen (Gate 3)", "actionType": "submit",
                               "payload": f"Run compliance screening for case {case.get('caseNumber')}"}
        if pre_status.get("insurance_history") not in ("Clear", "Cleared"):
            pending_gates.append(f"Gate 4: Insurance History Check ({pre_status.get('insurance_history', 'NotStarted')})")
            if not next_action:
                if pre_status.get("insurance_history") in ("Flagged", "Failed") and not is_demo():
                    # Re-running a flagged screen just flags it again — it needs an underwriter's review.
                    next_action = {"label": "Review in the case workspace", "actionType": "embed", "payload": f"case/{case_id}"}
                else:
                    next_action = {"label": "4. Insurance History (Gate 4)", "actionType": "submit",
                                   "payload": f"Run insurance history check for case {case.get('caseNumber')}"}
        if pre_status.get("medical_exam") not in ("Completed", "Waived", "NotRequired"):
            pending_gates.append(f"Gate 5: Medical Examination ({pre_status.get('medical_exam', 'NotAssessed')})")
            if not next_action:
                next_action = {"label": "5. Medical Exam (Gate 5)", "actionType": "submit",
                               "payload": f"Assess medical examination for case {case.get('caseNumber')}"}

        qa = []
        if next_action:
            qa.append(next_action)
        qa.append({"label": "Check Gate Status", "actionType": "submit",
                   "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"})
        qa.append({"label": "Open Workbench", "actionType": "embed", "payload": "underwriting"})

        return {
            "success": False,
            "message": (
                f"⚠️ **Pre-Underwriting Clearance Incomplete** for case **{case.get('caseNumber')}**.\n\n"
                f"The AI Risk Engine requires all 5 pre-underwriting clearance gates to be satisfied sequentially before evaluating risk:\n"
                + "\n".join(f"- {g}" for g in pending_gates)
                + f"\n\n👉 Next required step: **{next_action['label'] if next_action else 'Complete pending gates'}**."
            ),
            "pre_underwriting_status": pre_status,
            "quick_actions": qa,
        }

    missing = checklist.get("missing") or []
    if missing:
        upload_actions = [upload_documents_action(
            case_id, case.get("caseNumber") or "", case.get("customer_cnic") or args.get("cnic") or "", missing
        )]
        return {
            "success": False,
            "message": f"Missing {len(missing)} required document(s): {', '.join(missing)}.",
            "quick_actions": upload_actions + [{"label": "Retry Risk Assessment", "actionType": "submit", "payload": f"I've uploaded the documents. Please re-check and run the risk assessment for CNIC {case.get('customer_cnic') or args.get('cnic')}."}]
        }

    # Offload the execution to the client so it can stream the live steps to the UI.
    # Return a special marker so graph.py routes to the client_executor node
    # to avoid the LangGraph multiple-interrupt broadcast bug.
    return {
        "__client_execute__": True,
        "kind": "client_execute",
        "tool_call": {
            "name": "run_risk_assessment",
            "args": {"case_id": case_id, "case_number": case.get("caseNumber"), "customer": customer, "policy": policy}
        }
    }


# ═══════════════════════════════════════════════════════════════════════════
# Pre-Underwriting clearance — The 5 Gates
# ═══════════════════════════════════════════════════════════════════════════

def _gate_icon(status: str) -> str:
    s = (status or "").lower()
    if s in ("verified", "submitted", "passed", "cleared", "realized", "clear", "completed", "waived", "notrequired"):
        return "✅"
    if s in ("flagged", "failed", "rejected"):
        return "❌"
    return "⏳"


@handles("get_pre_underwriting_status")
async def _get_pre_underwriting_status(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    if uses_specialist_reviews(case):
        return await _HANDLERS["get_specialist_reviews"](args, ctx)
    case_id = _case_id(case)

    detail_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    detail_res.raise_for_status()
    detail = detail_res.json()

    pre = detail.get("pre_underwriting_status") or {}
    e_app = pre.get("e_application", "NotStarted")
    acr = pre.get("acr", "NotStarted")
    comp = pre.get("compliance", "NotRun")
    hist = pre.get("insurance_history", "NotStarted")
    med = pre.get("medical_exam", "NotAssessed")
    is_ready = bool(pre.get("is_ready"))

    # Requirement 1 is the document checklist; 2-6 are the five clearance gates
    # (the same six the case page's prerequisites checklist shows). The initial
    # premium is collected at issuance, not here.
    missing_docs: list[str] = []
    try:
        doc_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/document-checklist"))
        if doc_res.status_code == 200:
            missing_docs = doc_res.json().get("missing") or []
    except httpx.HTTPError:
        pass
    docs_status = f"Missing ({len(missing_docs)})" if missing_docs else "Complete"
    case_no = case.get("caseNumber")

    # (name, status, done?, short explanation of what the requirement needs)
    reqs = [
        ("Mandatory Documents Checklist", docs_status, not missing_docs,
         "Missing required document(s): " + ", ".join(missing_docs) + "." if missing_docs
         else "All required documents are uploaded."),
        ("Customer E-Application Questionnaire", e_app, e_app == "Verified",
         "The customer's health disclosures questionnaire — send the link, then verify it once submitted."),
        ("Agent's Confidential Report (ACR)", acr, acr == "Submitted",
         "The agent's own confidential assessment of the applicant, to be filed."),
        ("PEP & Sanctions Screening", comp, comp in ("Passed", "Cleared"),
         "PEP and AML screening of the applicant against watchlists."),
        ("Insurance History Clearance", hist, hist in ("Clear", "Cleared"),
         "Prior policy coverage and over-insurance history check."),
        ("Medical Examination / NML Grid", med, med in ("Completed", "Waived", "NotRequired"),
         "Non-medical limit grid or panel diagnostic check, depending on the cover amount."),
    ]
    done_count = sum(1 for _, _, ok, _ in reqs if ok)
    is_ready = is_ready and not missing_docs

    lines = []
    for i, (rname, rstatus, ok, rdetail) in enumerate(reqs, 1):
        icon = "✅" if ok else _gate_icon(rstatus)
        lines.append(f"{icon} **{i}. {rname}** — `{rstatus}`  \n   _{rdetail}_")
    summary = (
        f"### Underwriting requirements for case **{case_no}** — {done_count} / 7 ready\n\n"
        + "\n\n".join(lines) + "\n\n"
    )

    workspace = {"label": "Open the case workspace", "actionType": "embed", "payload": f"case/{case_id}"}
    if is_ready:
        summary += "**All 5 requirements are complete.** The case is ready for AI underwriting."
        qa = [
            {"label": "Run AI Underwriting", "actionType": "submit",
             "payload": f"Run risk assessment for case {case_no}"},
            {"label": "Cancel", "actionType": "submit",
             "payload": "Not right now — I'll run the risk assessment later."},
            workspace,
        ]
    else:
        qa = []
        if missing_docs:
            n, nxt = 1, "Upload the missing documents, one at a time."
            qa.append(upload_documents_action(case_id, case_no, case.get("customer_cnic") or "", missing_docs))
        elif e_app != "Verified":
            n, nxt = 2, "Send the e-application link to the customer."
            qa.append({"label": "Generate E-App Link", "actionType": "submit",
                       "payload": f"Generate e-application link for case {case_no}"})
            if e_app == "Submitted":
                qa.append({"label": "Verify E-Application", "actionType": "submit",
                           "payload": f"Verify e-application for case {case_no} action verify"})
        elif acr != "Submitted":
            n, nxt = 3, "File the agent's confidential report."
            qa.append({"label": "File ACR", "actionType": "submit",
                       "payload": f"Submit agent confidential report for case {case_no}"})
        elif comp not in ("Passed", "Cleared"):
            n, nxt = 4, "Run the PEP and sanctions screening."
            qa.append({"label": "Run PEP Check", "actionType": "submit",
                       "payload": f"Run compliance screening for case {case_no}"})
        elif hist not in ("Clear", "Cleared"):
            n, nxt = 5, "Run the insurance history check."
            qa.append({"label": "Run History Check", "actionType": "submit",
                       "payload": f"Run insurance history check for case {case_no}"})
        else:
            n, nxt = 6, "Assess the medical examination requirement."
            qa.append({"label": "Assess Medical", "actionType": "submit",
                       "payload": f"Assess medical examination for case {case_no}"})
        summary += f"👉 **Next — requirement {n} of 6:** {nxt}"
        qa.append(workspace)

    return {
        "success": True,
        "message": summary,
        "pre_underwriting_status": pre,
        "is_ready": is_ready,
        "quick_actions": qa[:5],
    }


def _link_delivery_line(invite_data: dict, who: str) -> str:
    """How the customer got their link — tenant-service emails it on invite."""
    to, status = invite_data.get("emailed_to"), invite_data.get("email_status")
    if status == "sent" and to:
        return f"📧 The link has been emailed to **{to}**. You can also share it directly:"
    if status == "failed":
        return f"⚠️ The email to **{to}** could not be sent — please share this secure link with {who}:"
    return f"⚠️ There is no email on record for {who} — please share this secure link with them:"


@handles("verify_e_application")
async def _verify_e_application(args: dict, ctx: Ctx) -> dict:
    action = args.get("action") or "invite"
    try:
        case = await _resolve_case(args, ctx)
    except LookupError:
        # A proposal made before cases were opened with it has no case yet. Sending the link is the user's request,
        # so open the case and carry on rather than stopping at "create a case first".
        case = await _case_for_open_proposal(args, ctx) if action == "invite" else None
        if not case:
            raise
    case_id = _case_id(case)
    cust_name = case.get("customer_name") or "the applicant"

    # Step 1: Check existing status first
    eapp_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/e-application"))
    current_status = eapp_res.json().get("status") if eapp_res.status_code == 200 else "NotSent"

    # If already verified
    if current_status == "Verified":
        return {
            "success": True,
            "message": (
                f"✅ **Gate 1: E-Application is already Verified** for case **{case.get('caseNumber')}**.\n"
                f"Applicant medical questionnaire and signed declarations are approved.\n\n"
                f"👉 Next Gate: **Gate 2: Agent Confidential Report (ACR)**."
            ),
            "status": "Verified",
            "quick_actions": [
                {"label": "2. Submit ACR (Gate 2)", "actionType": "submit",
                 "payload": f"Submit agent confidential report for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    # If action is verify and it's already Submitted by customer
    if action == "verify" and current_status == "Submitted":
        ver_res = await ctx.client.post(
            ctx.tsvc(f"/cases/{case_id}/e-application/verify"),
            json={"action": "approve", "notes": "E-Application verified by underwriter."}
        )
        ver_res.raise_for_status()
        ver_data = ver_res.json()
        route = f"case/{case_id}"
        return {
            "success": True,
            "message": (
                f"✅ **Gate 1: E-Application Verified** for case **{case.get('caseNumber')}**.\n"
                f"Customer submission has been reviewed and approved.\n\n"
                f"👉 Next Gate: **Gate 2: Agent Confidential Report (ACR)**."
            ),
            "status": ver_data.get("status"),
            "last_action": _action("verify_e_application", "case", case_id, route, "E-Application verified"),
            "quick_actions": [
                {"label": "2. Submit ACR (Gate 2)", "actionType": "submit",
                 "payload": f"Submit agent confidential report for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    # Verify asked for before the customer has submitted: report it without
    # re-issuing the invite — a new invite replaces the customer's link and
    # emails them again.
    if action == "verify" and current_status != "Submitted":
        return {
            "success": False,
            "message": (
                f"⏳ **Gate 1 Pending Customer Submission** for case **{case.get('caseNumber')}**\n\n"
                f"The customer **{cust_name}** has not yet completed and submitted their medical questionnaire & declaration "
                f"(status: `{current_status}`). Their link was emailed to them when it was issued.\n\n"
                f"Once submitted by the customer, click **Verify E-Application** below to approve it."
            ),
            "status": current_status,
            "quick_actions": [
                {"label": "Verify E-Application", "actionType": "submit",
                 "payload": f"Verify e-application for case {case.get('caseNumber')} action verify"},
                {"label": "Resend Link", "actionType": "submit",
                 "payload": f"Generate e-application link for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    # Step 2: Create or fetch invite token
    invite_res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/e-application/invite"))
    invite_res.raise_for_status()
    invite_data = invite_res.json()
    token = invite_data.get("token")
    link_path = invite_data.get("link_path")
    full_link = f"http://localhost:3000{link_path}" if link_path else ""
    # The e-application is two questionnaires (medical and financial), each with its own link.
    links = invite_data.get("parts") or [invite_data]

    # If action is auto_submit (used in bulk/demo journey runs)
    if action == "auto_submit" and is_demo():
        if token:
            try:
                demo_payload = {
                    "medical_questionnaire": {
                        "conditions": [],
                        "has_hospitalizations": False,
                        "has_surgeries": False,
                        "drug_use": False,
                        "disclosures": {},
                    },
                    "family_history": {"entries": []},
                    "lifestyle_habits": {"smoking": False, "alcohol": False},
                    "existing_insurance": {"has_existing_policies": False},
                    "declaration": {
                        "confirms_accurate": True,
                        "authorizes_records_access": True,
                        "not_signed_blank": True,
                        "understood_terms": True,
                        "signature_name": cust_name,
                    },
                }
                demo_payload["financial_profile"] = {
                    "employment": {"employment_type": "Salaried", "occupation": "", "employer_or_business": "", "years_in_role": ""},
                    "income": {"annual_income": "", "income_basis": "Gross"},
                    "commitments": {"has_loans": False}, "assets": {}, "funding": {"premium_payer": "Myself"},
                }
                # Each questionnaire's link keeps only its own sections of the same payload.
                for link in links:
                    part_token = link.get("token")
                    if not part_token:
                        continue
                    await ctx.client.put(f"{TENANT_SERVICE_URL}/public/e-application/{part_token}", json=demo_payload)
                    sub_res = await ctx.client.post(f"{TENANT_SERVICE_URL}/public/e-application/{part_token}/submit")
                    sub_res.raise_for_status()
            except Exception:
                pass
        ver_res = await ctx.client.post(
            ctx.tsvc(f"/cases/{case_id}/e-application/verify"),
            json={"action": "approve", "notes": "E-Application auto-submitted and verified."}
        )
        ver_res.raise_for_status()
        ver_data = ver_res.json()
        route = f"case/{case_id}"
        return {
            "success": True,
            "message": (
                f"✅ **Gate 1: E-Application Verified** for case **{case.get('caseNumber')}**.\n"
                f"Applicant medical questionnaire and declarations successfully recorded and approved.\n\n"
                f"👉 Next Gate: **Gate 2: Agent Confidential Report (ACR)**."
            ),
            "status": ver_data.get("status"),
            "last_action": _action("verify_e_application", "case", case_id, route, "E-Application verified"),
            "quick_actions": [
                {"label": "2. Submit ACR (Gate 2)", "actionType": "submit",
                 "payload": f"Submit agent confidential report for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    # Default / Invite flow: generate link for customer to fill
    return {
        "success": True,
        "message": (
            f"📋 **Gate 1: Customer E-Application Links Generated** for case **{case.get('caseNumber')}**\n\n"
            f"The customer fills and signs two questionnaires directly — medical, and financial. "
            f"{_link_delivery_line(invite_data, f'**{cust_name}**')}\n\n"
            + "".join(
                f"🔗 **[Open the {(link.get('part') or 'customer').title()} E-Application]"
                f"(http://localhost:3000{link.get('link_path')})**\n"
                for link in links if link.get("link_path")
            )
            + "\n*(These are public, tokenized links — the applicant does not need to log in)*.\n\n"
            "👉 **After the customer submits both**, click **Verify E-Application** below to review and approve it."
        ),
        "link_path": link_path,
        "full_link": full_link,
        "token": token,
        "status": "Sent",
        "quick_actions": [
            {"label": "Open Form (Customer View)", "actionType": "navigate", "payload": f"e-application/{token}"},
            {"label": "Verify E-Application", "actionType": "submit",
             "payload": f"Verify e-application for case {case.get('caseNumber')} action verify"},
            {"label": "Check Gate Status", "actionType": "submit",
             "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
        ],
    }


def _already_complete(case: dict, detail: dict, key: str, label: str) -> Optional[dict]:
    """A requirement that is already satisfied is reported, not run again — re-running would at best fail on a locked
    record (the head's Agent report covers a spouse) and at worst wipe a clearance (PEP screening is per policy)."""
    meta = next((g for g in _GATE_ORDER if g[0] == key), None)
    if meta is None or (detail.get("pre_underwriting_status") or {}).get(key) not in meta[3]:
        return None
    head = detail.get("family_head_case")
    # One proposer, one premium: whichever insured member does these first records them once for the whole family.
    why = (f" — recorded once for the whole family, on the head's case {head['case_number']}" if head
           else " — already recorded for the family" if len(detail.get("family_members") or []) > 1 else "")
    return {"success": True, "already_done": True,
            "message": f"✅ **{label}** is already complete for case **{case.get('caseNumber')}**{why}; nothing to do here."}


_SOURCE_TYPE_LABEL = {
    "AGENT": "Agent", "BROKER": "Broker", "BANCASSURANCE": "Bancassurance desk",
    "CORPORATE_AGENT": "Corporate agent", "DIRECT": "Direct sales", "DIGITAL": "Digital channel",
}


async def _request_acr_from_source(case: dict, case_id: str, ctx: Ctx, client_fill: dict) -> dict:
    """Gate 2 for staff: ask the case's acquisition source to file the ACR from the agent app."""
    case_no = case.get("caseNumber")
    status_chip = {"label": "Check Gate Status", "actionType": "submit",
                   "payload": f"Check pre-underwriting status for case {case_no}"}
    on_behalf = _anyway_chip(
        f"Submit agent confidential report for case {case_no} — yes, continue anyway (bypass_prerequisites true)"
    )
    res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/acr/request"))
    if res.status_code == 422:
        detail = (res.json() or {}).get("detail") if res.headers.get("content-type", "").startswith("application/json") else None
        return {
            "success": False,
            "status": "NoRecipient",
            "message": (
                f"⚠️ **Gate 2 (ACR) can't be requested for case {case_no}.**\n\n"
                f"{detail or 'The customer has no acquisition source or assigned agent to ask.'}"
            ),
            "quick_actions": [*on_behalf, status_chip],
        }
    res.raise_for_status()
    data = res.json()
    if data.get("self_request"):
        return client_fill        # the caller is the source — just let them file it

    who = data.get("recipient") or {}
    kind = _SOURCE_TYPE_LABEL.get(who.get("source_type") or "", "Assigned agent")
    source = who.get("source_name")
    via = f" — {kind}" + (f", {source}" if source and source != who.get("name") else "") + (
        f" ({who['source_code']})" if who.get("source_code") else "")
    lead = ("📨 **Already requested** — still waiting on" if data.get("already_requested")
            else "📨 **Agent's Confidential Report requested** from")
    return {
        "success": True,
        "status": "Requested",
        "message": (
            f"{lead} **{who.get('name', 'the acquisition source')}**{via} for case **{case_no}**.\n\n"
            "They've been notified in the agent app and file it there. "
            "As soon as they submit, the workflow moves on to **Gate 3: Compliance / PEP Screening** automatically."
        ),
        "last_action": _action("submit_agent_confidential_report", "case", case_id, f"case/{case_id}", "ACR requested"),
        "quick_actions": [status_chip, *on_behalf],
    }


@handles("submit_agent_confidential_report")
async def _submit_agent_confidential_report(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)

    # Prerequisite check: Gate 1 must be Verified
    detail_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    detail_res.raise_for_status()
    detail = detail_res.json()
    pre = detail.get("pre_underwriting_status") or {}
    e_app = pre.get("e_application", "NotStarted")

    done = _already_complete(case, detail, "acr", "Agent's Confidential Report")
    if done:
        return done

    if e_app != "Verified" and not args.get("bypass_prerequisites"):
        return {
            "success": False,
            "message": (
                f"⚠️ **Gate 2 (ACR) is not ready yet for Case {case.get('caseNumber')}**\n\n"
                f"**Required first:** Gate 1 (E-Application Verification) must be completed before filing the Agent Confidential Report.\n"
                f"Current E-Application Status: `{e_app}`.\n\n"
                f"{_anyway_hint()}"
            ),
            "status": "Locked",
            "quick_actions": [
                *_anyway_chip(f"Submit agent confidential report for case {case.get('caseNumber')} — yes, continue anyway (bypass_prerequisites true)"),
                {"label": "1. Generate E-App Link", "actionType": "submit",
                 "payload": f"Generate e-application link for case {case.get('caseNumber')}"},
                {"label": "Verify E-Application", "actionType": "submit",
                 "payload": f"Verify e-application for case {case.get('caseNumber')} action verify"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    # Real filings need the actual field agent's observations — only they were
    # present with the proposer. Everyone else is pointed at the agent rather
    # than allowed to fabricate the KYC/moral-hazard narrative on their behalf.
    # `auto_fill` is set only by the internal demo/autonomous-journey shortcut
    # below, which intentionally bypasses this (no human agent in that loop).
    #
    # Not a hard stop: for a demo the user can confirm ("Yes, continue anyway"),
    # which files a standard ACR on the agent's behalf like the demo journey does.
    if not (args.get("auto_fill") and is_demo()):
        role = (ctx.exec_ctx.role or "").strip().lower()
        client_fill = {
            "__client_execute__": True,
            "kind": "client_execute",
            "tool_call": {
                "name": "submit_agent_confidential_report",
                "args": {"case_id": case_id, "case_number": case.get("caseNumber")},
            },
        }
        if role == "agent":
            return client_fill
        if not args.get("bypass_prerequisites"):
            # Send it to whoever brought the customer in (agent, broker, bank
            # desk…). They file it from the agent app; submitting publishes
            # ACRSubmitted, which the copilot picks up over SSE and moves on.
            return await _request_acr_from_source(case, case_id, ctx, client_fill)
        # Non-agent who confirmed "continue anyway": fall through and file the
        # standard ACR on the agent's behalf (same path as the demo journey).

    rec_map = {
        "STANDARD_RISK": "Recommend",
        "SPECIAL_CONDITIONS": "RecommendWithCaution",
        "DECLINE": "DoNotRecommend",
        "Recommend": "Recommend",
        "RecommendWithCaution": "RecommendWithCaution",
        "DoNotRecommend": "DoNotRecommend",
    }
    raw_rec = args.get("recommendation") or "Recommend"
    rec_val = rec_map.get(raw_rec, "Recommend")

    # Step 1: Draft ACR
    acr_payload = {
        "known_proposer_since": "2 years",
        "relationship_to_proposer": "Client",
        "purpose_of_insurance": "Family financial security",
        "financial_interest_explained": True,
        "adverse_info_known": False,
        "occupation_verified": True,
        "income_source_verified": True,
        "health_appearance_note": "Good physical health and active lifestyle observed.",
        "terms_explained_to_proposer": True,
        "identity_verified_kyc": True,
        "signature_obtained_in_presence": True,
        "recommendation": rec_val,
        "remarks": args.get("remarks") or "Applicant verified in person. Moral hazard and financial standing satisfactory.",
    }
    upsert_res = await ctx.client.put(ctx.tsvc(f"/cases/{case_id}/acr"), json=acr_payload)
    upsert_res.raise_for_status()

    # Step 2: Submit ACR
    sub_res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/acr/submit"))
    sub_res.raise_for_status()
    sub_data = sub_res.json()

    route = f"case/{case_id}"
    return {
        "success": True,
        "message": (
            f"✅ **Gate 2: Agent Confidential Report (ACR) Submitted** for case **{case.get('caseNumber')}**.\n"
            f"- **Recommendation**: `{sub_data.get('recommendation')}`\n"
            f"- **KYC & Moral Hazard**: Verified\n\n"
            f"👉 Next Gate: **Gate 3: Compliance / PEP Screening**."
        ),
        "status": sub_data.get("status"),
        "last_action": _action("submit_agent_confidential_report", "case", case_id, route, "ACR submitted"),
        "quick_actions": [
            {"label": "3. Compliance Screen (Gate 3)", "actionType": "submit",
             "payload": f"Run compliance screening for case {case.get('caseNumber')}"},
            {"label": "Check Gate Status", "actionType": "submit",
             "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
        ],
    }


@handles("run_compliance_screening")
async def _run_compliance_screening(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)

    # Prerequisite check: Gate 2 must be Submitted
    detail_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    detail_res.raise_for_status()
    detail = detail_res.json()
    pre = detail.get("pre_underwriting_status") or {}
    acr_status = pre.get("acr", "NotStarted")

    # Screening again replaces every check row — it would wipe a clearance the family policy already has.
    done = _already_complete(case, detail, "compliance", "PEP & Sanctions Screening")
    if done:
        return done

    if acr_status not in ("Submitted", "Waived") and not args.get("bypass_prerequisites"):
        return {
            "success": False,
            "message": (
                f"⚠️ **Gate 3 (PEP / Sanctions Screening) is not ready yet for Case {case.get('caseNumber')}**\n\n"
                f"**Required first:** Gate 2 (Agent Confidential Report) must be filed and submitted before running PEP / Sanctions Compliance Screening.\n"
                f"Current ACR Status: `{acr_status}`.\n\n"
                f"{_anyway_hint()}"
            ),
            "status": "Locked",
            "quick_actions": [
                *_anyway_chip(f"Run compliance screening for case {case.get('caseNumber')} — yes, continue anyway (bypass_prerequisites true)"),
                {"label": "2. Submit ACR (Gate 2)", "actionType": "submit",
                 "payload": f"Submit agent confidential report for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/compliance/run"))
    res.raise_for_status()
    data = res.json()
    status = data.get("overall_status", "Passed")
    checks = data.get("checks") or []

    checks_summary = "\n".join(
        f"- **{c.get('check_type')}**: `{c.get('status')}` — {(c.get('details') or {}).get('note', '')}"
        for c in checks
    ) or "- No checks were run."

    route = f"case/{case_id}"

    if status != "Passed":
        return {
            "success": False,
            "message": (
                f"⚠️ **Gate 3: Compliance Screening ({status})** for case **{case.get('caseNumber')}**.\n\n"
                f"{checks_summary}\n\n"
                f"One or more checks need manual review before this gate can clear. "
                f"You can proceed anyway if the flag has been reviewed and is acceptable."
            ),
            "status": status,
            "checks": checks,
            "quick_actions": [
                {"label": "Proceed Anyway", "actionType": "submit",
                 "payload": f"Proceed anyway despite compliance flags for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    return {
        "success": True,
        "message": (
            f"✅ **Gate 3: Compliance Screening ({status})** for case **{case.get('caseNumber')}**.\n\n"
            f"{checks_summary}\n\n"
            f"Sanctions, PEP, AML, and SECP compliance checks completed.\n\n"
            f"👉 Next Gate: **Gate 4: Industry Insurance History Check**."
        ),
        "status": status,
        "checks": checks,
        "last_action": _action("run_compliance_screening", "case", case_id, route, f"Compliance {status}"),
        "quick_actions": [
            {"label": "4. Insurance History (Gate 4)", "actionType": "submit",
             "payload": f"Run insurance history check for case {case.get('caseNumber')}"},
            {"label": "Check Gate Status", "actionType": "submit",
             "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
        ],
    }


@handles("override_compliance_screening")
async def _override_compliance_screening(args: dict, ctx: Ctx) -> dict:
    """'Proceed Anyway' — clears every currently-flagged compliance check for
    the case, same as the Underwriting workbench's override button."""
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)

    detail_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    detail_res.raise_for_status()
    detail = detail_res.json()
    pre = detail.get("pre_underwriting_status") or {}

    if pre.get("compliance") == "Passed":
        return {
            "success": True,
            "message": f"Gate 3 (Compliance) is already **Passed** for case **{case.get('caseNumber')}** — nothing to override.",
            "status": "Passed",
            "quick_actions": [
                {"label": "4. Insurance History (Gate 4)", "actionType": "submit",
                 "payload": f"Run insurance history check for case {case.get('caseNumber')}"},
            ],
        }

    res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/compliance/run"))
    res.raise_for_status()
    data = res.json()
    checks = data.get("checks") or []
    flagged = [c for c in checks if c.get("status") == "Flagged"]

    for chk in flagged:
        clear_res = await ctx.client.post(
            ctx.tsvc(f"/compliance/{chk['id']}/clear"),
            json={"cleared_by": "AI Copilot (agent override)", "note": "Proceeded anyway via chat after manual review."},
        )
        clear_res.raise_for_status()

    route = f"case/{case_id}"
    return {
        "success": True,
        "message": (
            f"✅ **Gate 3: Compliance override applied** for case **{case.get('caseNumber')}**.\n\n"
            f"{len(flagged)} flagged check(s) cleared after manual review.\n\n"
            f"👉 Next Gate: **Gate 4: Industry Insurance History Check**."
        ),
        "status": "Passed",
        "last_action": _action("override_compliance_screening", "case", case_id, route, "Compliance override applied"),
        "quick_actions": [
            {"label": "4. Insurance History (Gate 4)", "actionType": "submit",
             "payload": f"Run insurance history check for case {case.get('caseNumber')}"},
            {"label": "Check Gate Status", "actionType": "submit",
             "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
        ],
    }


@handles("run_insurance_history_check")
async def _run_insurance_history_check(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)

    # Prerequisite check: Gate 3 (compliance) must be Passed. The initial
    # premium is collected at issuance, so it is not a prerequisite here.
    detail_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    detail_res.raise_for_status()
    detail = detail_res.json()
    pre = detail.get("pre_underwriting_status") or {}
    comp_status = pre.get("compliance", "NotRun")

    # The financial underwriter runs the history check as part of their own review, in no fixed gate order.
    specialist = ctx.exec_ctx.role == "Financial Underwriter"
    if comp_status not in ("Passed", "Cleared") and not args.get("bypass_prerequisites") and not specialist:
        return {
            "success": False,
            "message": (
                f"⚠️ **Gate 4 (SECP Insurance History) is not ready yet for Case {case.get('caseNumber')}**\n\n"
                f"**Required first:** Gate 3 (PEP & Sanctions Screening) must be passed before conducting cross-industry insurance history screening.\n"
                f"Current Compliance Status: `{comp_status}`.\n\n"
                f"{_anyway_hint()}"
            ),
            "status": "Locked",
            "quick_actions": [
                *_anyway_chip(f"Run insurance history check for case {case.get('caseNumber')} — yes, continue anyway (bypass_prerequisites true)"),
                {"label": "3. Compliance Screen (Gate 3)", "actionType": "submit",
                 "payload": f"Run compliance screening for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/insurance-history/run"))
    res.raise_for_status()
    data = res.json()

    status = data.get("status", "Clear")
    agg_sum = data.get("aggregate_sum_assured") or 0.0
    hlv_ratio = data.get("hlv_ratio")
    hlv_str = f"{hlv_ratio:.1f}x" if hlv_ratio is not None else "Within Normal Limit"
    findings = data.get("findings") or []

    findings_txt = "\n".join(f"- {f.get('title', '')}: {f.get('detail', '')}" for f in findings) if findings else "- No policy churning, non-disclosure, or HLV over-exposure found."
    route = f"case/{case_id}"

    # A flagged screen (typically HLV over-exposure: the cover is large for the declared income)
    # blocks Gate 5 until someone accepts it. Demo mode accepts it automatically, the same way
    # flagged compliance checks are cleared there; otherwise it stays a real hold for an underwriter.
    demo_cleared = False
    if status == "Flagged" and is_demo():
        try:
            clr = await ctx.client.post(
                ctx.tsvc(f"/cases/{case_id}/insurance-history/clear"),
                json={"note": "Demo mode: flagged finding accepted automatically"},
            )
            if clr.status_code < 400:
                status, demo_cleared = clr.json().get("status", "Clear"), True
        except httpx.HTTPError:
            pass

    held = status in ("Flagged", "Failed")
    if held:
        headline = f"⚠️ **Gate 4: SECP Insurance History Screen ({status})** for case **{case.get('caseNumber')}**."
        tail = ("👉 **This gate is on hold.** An underwriter must review the findings and accept or reject them before the "
                "medical examination (Gate 5) can start — the case workspace has the review button.")
        actions = [
            {"label": "Open the case workspace", "actionType": "embed", "payload": f"case/{case_id}"},
            {"label": "Check Gate Status", "actionType": "submit",
             "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
        ]
    else:
        headline = f"✅ **Gate 4: SECP Insurance History Screen ({status})** for case **{case.get('caseNumber')}**."
        tail = (("The screen was flagged and has been accepted automatically (demo mode).\n\n" if demo_cleared else "")
                + "👉 Next Gate: **Gate 5: Medical Examination & NML Assessment**.")
        actions = [
            {"label": "5. Medical Exam (Gate 5)", "actionType": "submit",
             "payload": f"Assess medical examination for case {case.get('caseNumber')}"},
            {"label": "Check Gate Status", "actionType": "submit",
             "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
        ]

    if specialist:
        tail = ("👉 This gate is on hold — accept or reject the findings on the application before AI financial underwriting."
                if held else "👉 Next: AI financial underwriting, once the financial e-application and documents are in.")
        actions = [
            {"label": "What's next?", "actionType": "submit", "payload": f"Show my underwriting review for case {case.get('caseNumber')}"},
            {"label": "Open the application", "actionType": "embed", "payload": f"case/{case_id}"},
        ]
    return {
        "success": True,
        "message": (
            f"{headline}\n\n"
            f"- **Aggregate Sum Assured at Risk**: PKR {agg_sum:,.0f}\n"
            f"- **Human Life Value (HLV) Exposure**: {hlv_str}\n\n"
            f"**Findings:**\n{findings_txt}\n\n"
            f"{tail}"
        ),
        "status": status,
        "aggregate_sum_assured": agg_sum,
        "last_action": _action("run_insurance_history_check", "case", case_id, route, f"Insurance history {status}"),
        "quick_actions": actions,
    }


@handles("assess_medical_examination")
async def _assess_medical_examination(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)
    auto_complete = bool(args.get("auto_complete", False)) and is_demo()

    # Prerequisite check: Gate 4 must be Clear or Cleared
    detail_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    detail_res.raise_for_status()
    detail = detail_res.json()
    pre = detail.get("pre_underwriting_status") or {}
    hist_status = pre.get("insurance_history", "NotStarted")

    if hist_status not in ("Clear", "Cleared") and not args.get("bypass_prerequisites"):
        return {
            "success": False,
            "message": (
                f"⚠️ **Gate 5 (Medical Examination) is not ready yet for Case {case.get('caseNumber')}**\n\n"
                f"**Required first:** Gate 4 (Insurance History Check) must be completed before assessing Non-Medical Limits (NML) and diagnostic exams.\n"
                f"Current History Status: `{hist_status}`.\n\n"
                f"{_anyway_hint()}"
            ),
            "status": "Locked",
            "quick_actions": [
                *_anyway_chip(f"Assess medical examination for case {case.get('caseNumber')} — yes, continue anyway (bypass_prerequisites true)"),
                {"label": "4. Insurance History (Gate 4)", "actionType": "submit",
                 "payload": f"Run insurance history check for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    # Step 1: Run NML Grid assessment
    assess_res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/medical-exam/assess"))
    assess_res.raise_for_status()
    order = assess_res.json()

    st = order.get("status")
    req_tests = order.get("required_tests") or []
    nml = order.get("non_medical_limit")
    nml_str = f"PKR {nml:,.0f}" if nml else "Standard Grid Limit"

    if st == "NotRequired":
        route = f"case/{case_id}"
        return {
            "success": True,
            "message": (
                f"✅ **Gate 5: Medical Examination Cleared (Not Required)** for case **{case.get('caseNumber')}**.\n\n"
                f"- Applicant is within Non-Medical Limit ({nml_str}).\n"
                f"- No adverse medical disclosures flagged.\n\n"
                f"🎉 **All 5 Pre-Underwriting Clearance Gates Completed!**\n"
                f"The case is now 100% ready for AI Risk Assessment."
            ),
            "status": "NotRequired",
            "last_action": _action("assess_medical_examination", "case", case_id, route, "Medical exam not required"),
            "quick_actions": [
                {"label": "Run AI Risk Assessment", "actionType": "submit",
                 "payload": f"Run risk assessment for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    if st in ("Completed", "Waived"):
        route = f"case/{case_id}"
        return {
            "success": True,
            "message": (
                f"✅ **Gate 5: Medical Examination ({st})** for case **{case.get('caseNumber')}**.\n\n"
                f"🎉 **All 5 Pre-Underwriting Clearance Gates Completed!**\n"
                f"The case is now 100% ready for AI Risk Assessment."
            ),
            "status": st,
            "quick_actions": [
                {"label": "Run AI Risk Assessment", "actionType": "submit",
                 "payload": f"Run risk assessment for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    test_names = ", ".join(t.get("name", t.get("code", "")) for t in req_tests) if req_tests else "Standard Panel"
    route = f"case/{case_id}"

    # Internal demo/autonomous-journey shortcut only — no human agent or
    # customer in that loop, so fabricate a scheduled visit and normal
    # results instead of waiting on the real booking link below.
    if auto_complete:
        clinics_res = await ctx.client.get(ctx.tsvc("/panel-clinics"))
        clinics = clinics_res.json() if clinics_res.status_code == 200 else []
        clinic_id = clinics[0].get("id") if clinics else None

        if clinic_id:
            try:
                from datetime import datetime, timedelta
                appt_time = (datetime.utcnow() + timedelta(days=2)).isoformat()
                await ctx.client.post(
                    ctx.tsvc(f"/cases/{case_id}/medical-exam/schedule"),
                    json={"clinic_id": clinic_id, "appointment_at": appt_time, "home_sampling": False, "note": "Auto-scheduled panel clinic visit"}
                )
            except Exception:
                pass

        normal_results = {
            "FBS": {"value": 92, "unit": "mg/dL"},
            "LIPID": {"value": 175, "unit": "mg/dL"},
            "RUA": {"value": "Normal", "unit": "qualitative"},
            "ECG": {"value": "Normal Sinus Rhythm", "unit": "text"},
            "CXR": {"value": "Clear Lung Fields", "unit": "text"},
            "HIV": {"value": "Negative", "unit": "qualitative"},
            "HBSAG": {"value": "Negative", "unit": "qualitative"},
            "HCV": {"value": "Negative", "unit": "qualitative"},
        }
        res_payload = {t.get("code", "FBS"): normal_results.get(t.get("code", "FBS"), {"value": "Normal"}) for t in req_tests}
        if not res_payload:
            res_payload = {"FBS": {"value": 92, "unit": "mg/dL"}, "LIPID": {"value": 175, "unit": "mg/dL"}}

        res_res = await ctx.client.post(
            ctx.tsvc(f"/cases/{case_id}/medical-exam/result"),
            json={"results": res_payload, "reported_by": "Chughtai Panel Pathology Lab"}
        )
        res_res.raise_for_status()
        order = res_res.json()

        return {
            "success": True,
            "message": (
                f"✅ **Gate 5: Medical Examination Completed** for case **{case.get('caseNumber')}**.\n\n"
                f"- **Mandated Tests**: {test_names}\n"
                f"- **Panel Diagnostic Verdict**: `{order.get('outcome', 'Standard')}` (All normal readings)\n"
                f"- **Status**: Completed.\n\n"
                f"🎉 **All 5 Pre-Underwriting Clearance Gates Completed!**\n"
                f"The case is now 100% ready for AI Risk Assessment."
            ),
            "status": "Completed",
            "last_action": _action("assess_medical_examination", "case", case_id, route, "Medical examination completed"),
            "quick_actions": [
                {"label": "Run AI Risk Assessment", "actionType": "submit",
                 "payload": f"Run risk assessment for case {case.get('caseNumber')}"},
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    # Real flow: already invited — just point back at the pending link/status
    # instead of re-inviting (a fresh invite would issue a new token).
    if st == "Invited":
        return {
            "success": True,
            "message": (
                f"📋 **Gate 5: Medical Examination — Awaiting Customer** for case **{case.get('caseNumber')}**.\n\n"
                f"- **Mandated Tests**: {test_names}\n\n"
                f"A booking link has already been sent. The gate clears automatically once the customer books "
                f"a panel clinic slot and completes the exam."
            ),
            "status": "Invited",
            "quick_actions": [
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    if st == "Scheduled":
        return {
            "success": True,
            "message": (
                f"🗓️ **Gate 5: Medical Examination — Scheduled** for case **{case.get('caseNumber')}**.\n\n"
                f"- **Mandated Tests**: {test_names}\n\n"
                f"The customer has booked their panel clinic appointment. The gate clears once the exam is "
                f"completed and results are recorded."
            ),
            "status": "Scheduled",
            "quick_actions": [
                {"label": "Check Gate Status", "actionType": "submit",
                 "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
            ],
        }

    # Not yet invited — generate the real tokenized booking link, same
    # two-step pattern as Gate 1's E-Application (invite now, gate clears
    # later once the customer actually completes it).
    invite_res = await ctx.client.post(ctx.tsvc(f"/cases/{case_id}/medical-exam/invite"))
    invite_res.raise_for_status()
    invite_data = invite_res.json()
    link_path = invite_data.get("link_path")
    full_link = f"http://localhost:3000{link_path}" if link_path else ""

    return {
        "success": True,
        "message": (
            f"📋 **Gate 5: Medical Examination Link Generated** for case **{case.get('caseNumber')}**\n\n"
            f"- **Mandated Tests**: {test_names}\n\n"
            f"The customer sees the required tests and approved labs, then uploads their reports. "
            f"{_link_delivery_line(invite_data, 'the customer')}\n\n"
            f"🔗 **[Open Medical Exam Booking Form]({full_link})**\n"
            f"`{full_link}`\n\n"
            f"*(This is a public, tokenized link — the applicant does not need to log in)*.\n\n"
            f"👉 **The gate clears automatically** once the customer books and completes the exam — no further action needed here."
        ),
        "link_path": link_path,
        "full_link": full_link,
        "token": invite_data.get("token"),
        "status": "Invited",
        "quick_actions": [
            {"label": "Open Form (Customer View)", "actionType": "navigate", "payload": f"medical-exam/{invite_data.get('token')}"},
            {"label": "Check Gate Status", "actionType": "submit",
             "payload": f"Check pre-underwriting status for case {case.get('caseNumber')}"},
        ],
    }


@handles("run_pre_underwriting_clearance")
async def _run_pre_underwriting_clearance(args: dict, ctx: Ctx) -> dict:
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)
    case_no = case.get("caseNumber")

    # Demo only: fabricate and clear all 5 gates in one go. Otherwise this is a
    # status report — every gate has to be completed for real, one at a time.
    if is_demo():
        await _verify_e_application({"case_number": case_no, "action": "auto_submit"}, ctx)
        await _submit_agent_confidential_report({"case_number": case_no, "auto_fill": True}, ctx)
        await _run_compliance_screening({"case_number": case_no}, ctx)
        await _run_insurance_history_check({"case_number": case_no}, ctx)
        await _assess_medical_examination({"case_number": case_no, "auto_complete": True}, ctx)

    # Verify final status — each gate call above returns its own success/
    # failure but was fired without checking it (some gates have hard
    # prerequisites on the one before, e.g. History requires Compliance actually
    # Passed, not just attempted) — so the only trustworthy signal of what
    # really happened is re-reading the case fresh, not assuming the calls
    # above all succeeded just because none of them raised.
    detail_res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
    detail_res.raise_for_status()
    detail = detail_res.json()
    pre = detail.get("pre_underwriting_status") or {}
    is_ready = bool(pre.get("is_ready"))

    e_app = pre.get("e_application", "NotStarted")
    acr = pre.get("acr", "NotStarted")
    comp = pre.get("compliance", "NotRun")
    hist = pre.get("insurance_history", "NotStarted")
    med = pre.get("medical_exam", "NotAssessed")

    route = f"case/{case_id}"
    table = (
        f"| Gate | Step | Status |\n"
        f"| :--- | :--- | :--- |\n"
        f"| Gate 1 | **E-Application** | {_gate_icon(e_app)} `{e_app}` |\n"
        f"| Gate 2 | **Agent Confidential Report (ACR)** | {_gate_icon(acr)} `{acr}` |\n"
        f"| Gate 3 | **Compliance / PEP Screening** | {_gate_icon(comp)} `{comp}` |\n"
        f"| Gate 4 | **SECP Insurance History Check** | {_gate_icon(hist)} `{hist}` |\n"
        f"| Gate 5 | **Medical Examination (NML)** | {_gate_icon(med)} `{med}` |\n"
    )

    if is_ready:
        return {
            "success": True,
            "message": f"🎉 **All 5 Pre-Underwriting Clearance Gates Completed** for case **{case_no}**!\n\n{table}\n**The case is now 100% ready for AI Risk Assessment.**",
            "pre_underwriting_status": pre,
            "is_ready": True,
            "last_action": _action("run_pre_underwriting_clearance", "case", case_id, route, "All 5 gates cleared"),
            "quick_actions": [
                {"label": "Run AI Risk Assessment", "actionType": "submit",
                 "payload": f"Run risk assessment for case {case_no}"},
                {"label": "Open Underwriting Workbench", "actionType": "embed", "payload": "underwriting"},
            ],
        }

    # Genuinely not ready — one of the sequential gates blocked a later one
    # (most commonly Gate 3 flagged rather than passed, which locks 4–5).
    # Report the real state and the real next step instead of the blanket
    # "completed" claim this used to make regardless of what happened.
    qa = []
    if e_app != "Verified":
        qa.append({"label": "1. Generate E-App Link", "actionType": "submit",
                   "payload": f"Generate e-application link for case {case_no}"})
    elif acr != "Submitted":
        qa.append({"label": "2. Submit ACR", "actionType": "submit",
                   "payload": f"Submit agent confidential report for case {case_no}"})
    elif comp not in ("Passed", "Cleared"):
        if is_demo():
            qa.append({"label": "Clear Flagged Compliance Check", "actionType": "submit",
                       "payload": f"Proceed anyway despite compliance flags for case {case_no}"})
        else:
            qa.append({"label": "3. Compliance Screen", "actionType": "submit",
                       "payload": f"Run compliance screening for case {case_no}"})
    elif hist not in ("Clear", "Cleared"):
        qa.append({"label": "4. Check Insurance History", "actionType": "submit",
                   "payload": f"Run insurance history check for case {case_no}"})
    elif med not in ("Completed", "Waived", "NotRequired"):
        qa.append({"label": "5. Assess Medical Exam", "actionType": "submit",
                   "payload": f"Assess medical examination for case {case_no}"})
    qa.append({"label": "Check Gate Status", "actionType": "submit",
               "payload": f"Check pre-underwriting status for case {case_no}"})

    return {
        "success": False,
        "message": f"⚠️ **Pre-Underwriting Clearance Incomplete** for case **{case_no}**.\n\n{table}\nOne or more gates need attention before this case is ready for AI Risk Assessment.",
        "pre_underwriting_status": pre,
        "is_ready": False,
        "quick_actions": qa[:4],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Policy lifecycle — steps 5–7 (approve → issue → activate)
# ═══════════════════════════════════════════════════════════════════════════


async def _resolve_policy_for_case(ctx: Ctx, case: dict) -> Optional[dict]:
    """Given a case, find its associated policy from the case detail."""
    case_id = _case_id(case)
    try:
        res = await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))
        res.raise_for_status()
        detail = res.json()
        return detail.get("policy")
    except httpx.HTTPError:
        return None


async def _find_policy_by_customer(ctx: Ctx, cnic: Optional[str] = None, name: Optional[str] = None) -> Optional[dict]:
    """Find a policy by looking up the customer's policies."""
    res = await ctx.client.get(ctx.tsvc("/policies"))
    res.raise_for_status()
    policies = res.json()
    if cnic:
        for p in policies:
            if p.get("customer_name", "").lower().strip() in (name or "").lower().strip() or True:
                # Try to match via case
                pass
    # Return first policy in issuance-ready status
    for p in policies:
        st = (p.get("status") or "").lower()
        if st in ("approved", "acceptedwithloadings", "pendingpayment", "active"):
            if cnic and name:
                if name.lower() in (p.get("customer_name") or "").lower():
                    return p
            elif cnic:
                return p
    return policies[0] if policies else None


@handles("approve_case")
async def _approve_case(args: dict, ctx: Ctx) -> dict:
    """Step 5 — Approve the case after risk assessment, moving it to the
    policy issuance queue."""
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)

    # Check current status — only cases in Under Review or InProgress can be approved
    current_status = case.get("caseStatus", "")
    if current_status == "Approved":
        route = "policy-issuance"
        return {
            "success": True,
            "message": f"Case **{case.get('caseNumber')}** is already **Approved** and should be visible in the Policy Issuance queue.",
            "navigate": {**_nav("policy-issuance"), "embed": True},
            "quick_actions": [
                {"label": "Open Policy Issuance", "actionType": "embed", "payload": route},
                {"label": "Check Pre-Issuance Status", "actionType": "submit",
                 "payload": f"Check the pre-issuance status for case {case.get('caseNumber')}"},
            ],
        }

    # Approval never bypasses the gates: incomplete pre-underwriting or a missing
    # risk assessment blocks it (demo mode may continue anyway on request).
    blockers = approval_blockers(case)
    if blockers and not (is_demo() and args.get("bypass_prerequisites")):
        state = application_state(case)
        return {
            "success": False, "error_code": "blocked", "retryable": False,
            "error": f"**{case.get('caseNumber')}** can't be approved yet: {'; '.join(blockers)}.",
            "state": state,
            "quick_actions": [{k: a[k] for k in ("label", "actionType", "payload")} for a in state["allowed_actions"][:2]]
            + _anyway_chip(f"Approve case {case.get('caseNumber')} — yes, continue anyway (bypass_prerequisites true)"),
        }

    # Move to Approved
    res = await ctx.client.patch(ctx.tsvc(f"/cases/{case_id}/status"), json={"status": "Approved"})
    res.raise_for_status()

    route = "policy-issuance"
    # A family floater covers the head and, if chosen, a fully insured spouse: the policy is only approved
    # once every insured life has been underwritten and approved, so don't offer to issue it yet.
    try:
        detail = (await ctx.client.get(ctx.tsvc(f"/cases/{case_id}/detail"))).json()
        waiting = detail.get("family_underwriting_pending") or []
    except Exception:
        waiting = []
    if waiting:
        names = ", ".join(f"**{w['name']}**" for w in waiting)
        return {
            "success": True,
            "message": f"Case **{case.get('caseNumber')}** is **Approved** ✓ — but the family policy can't be issued yet: "
                       f"{names} still need{'s' if len(waiting) == 1 else ''} to be underwritten and approved first.",
            "last_action": _action("approve_case", "case", case_id, route, f"{case.get('caseNumber')} approved"),
            "quick_actions": [
                {"label": f"Underwrite {w['name']}", "actionType": "uw_requirements",
                 "payload": json.dumps({"caseId": w["case_id"], "caseNo": w["case_number"]})} for w in waiting
            ],
        }
    issue_case = await _issuance_case({"case_number": case.get("caseNumber")}, ctx)
    issue_no = issue_case.get("caseNumber") or case.get("caseNumber")
    on_head = issue_no != case.get("caseNumber")
    return {
        "success": True,
        "message": f"Case **{case.get('caseNumber')}** has been **Approved** ✓\n"
                    + (f"The family policy is issued to the head, on the head's case **{issue_no}**.\n" if on_head else "")
                    + "Do you want to issue the policy now?",
        "last_action": _action("approve_case", "case", case_id, route, f"{case.get('caseNumber')} approved"),
        # No auto-navigate here — this used to pop a new tab the instant this
        # message arrived, before the user even chose Yes or No. Nothing
        # should open on its own once past pre-underwriting; the buttons
        # below cover both real choices without leaving the chat.
        "quick_actions": [
            {"label": "Yes — Issue Policy", "actionType": "submit",
             "payload": f"Run pre-issuance verification and issue the policy for case {issue_no}"},
            {"label": "No — Not Yet", "actionType": "submit",
             "payload": "Okay, I'll issue the policy later."},
        ],
    }


@handles("get_pre_issuance_status")
async def _get_pre_issuance_status(args: dict, ctx: Ctx) -> dict:
    """Step 6a — Fetch the 4-step pre-issuance readiness checklist for a
    policy associated with a case/customer."""
    case = await _issuance_case(args, ctx)
    case_id = _case_id(case)

    # Get the policy from the case detail
    policy = await _resolve_policy_for_case(ctx, case)
    if not policy:
        return {
            "success": False,
            "message": f"No policy/proposal found for case **{case.get('caseNumber')}**. Create a proposal first.",
            "quick_actions": [
                {"label": "Create Proposal", "actionType": "submit",
                 "payload": f"Create a proposal for case {case.get('caseNumber')}"},
            ],
        }

    policy_id = policy.get("id")
    # Fetch pre-issuance readiness
    res = await ctx.client.get(ctx.tsvc(f"/policies/{policy_id}/pre-issuance"))
    res.raise_for_status()
    readiness = res.json()

    steps = readiness.get("steps", {})
    ready = readiness.get("ready_to_issue", False)
    blockers = readiness.get("blockers", [])
    warnings = readiness.get("warnings", [])

    # Build a readable summary
    lines = [f"Pre-issuance status for **{case.get('caseNumber')}** (Policy: {readiness.get('status')}):"]
    for i, (key, label) in enumerate([
        ("revised_terms", "Accept Revised Terms"),
        ("requirements", "Clear Requirements"),
        ("compliance", "Compliance Checks"),
        ("beneficiaries", "Capture Beneficiaries"),
    ], 1):
        step = steps.get(key, {})
        status = step.get("status", "unknown")
        icon = "✅" if status in ("not_required", "accepted", "complete", "clear", "valid", "paid") else "⏳" if status == "none" else "❌"
        lines.append(f"{i}. {icon} {label}: **{status}**")

    if ready:
        lines.append("\n✅ **All gates cleared — ready to issue!**")
    else:
        if blockers:
            lines.append(f"\n⚠️ Blockers: {', '.join(blockers)}")
        if warnings:
            lines.append(f"ℹ️ Warnings{' (demo bypass)' if is_demo() else ''}: {'; '.join(warnings)}")

    qa = []
    if not ready or warnings:
        qa.append({"label": "Run Verification", "actionType": "submit",
                    "payload": f"Run pre-issuance verification for case {case.get('caseNumber')}"})
    if ready:
        qa.append({"label": "Issue Policy", "actionType": "submit",
                    "payload": f"Issue policy for case {case.get('caseNumber')}"})
    qa.append({"label": "Open Policy Issuance", "actionType": "embed", "payload": "policy-issuance"})

    return {
        "success": True,
        "message": "\n".join(lines),
        "readiness": readiness,
        "policy_id": policy_id,
        "quick_actions": qa,
    }


@handles("run_pre_issuance_verification")
async def _run_pre_issuance_verification(args: dict, ctx: Ctx) -> dict:
    """Step 6b — Automatically run through the 4 pre-issuance verification
    steps: seed requirements, verify them, run compliance, and clear flags.
    Returns the updated readiness status for user approval."""
    case = await _issuance_case(args, ctx)
    case_id = _case_id(case)

    policy = await _resolve_policy_for_case(ctx, case)
    if not policy:
        return {
            "success": False,
            "message": f"No policy found for case **{case.get('caseNumber')}**.",
        }

    policy_id = policy.get("id")
    tid = ctx.tenant_id
    completed_steps = []

    # Step 1: Seed and verify requirements
    try:
        # Create requirement checklist (idempotent)
        req_res = await ctx.client.post(ctx.tsvc(f"/policies/{policy_id}/requirements"))
        req_res.raise_for_status()
        completed_steps.append("Requirements checklist seeded")
    except httpx.HTTPError:
        completed_steps.append("Requirements already seeded")

    # Fetch all requirements and verify/waive them. Demo only: outside it each
    # requirement has to be verified by the person who actually reviews it.
    try:
        reqs_res = await ctx.client.get(ctx.tsvc(f"/policies/{policy_id}/requirements"))
        reqs_res.raise_for_status()
        reqs = reqs_res.json()
        verified_count = 0
        for req in reqs:
            if is_demo() and req.get("status") not in ("Verified", "Waived"):
                try:
                    await ctx.client.post(
                        ctx.tsvc(f"/requirements/{req['id']}/verify"),
                        json={"actor": "ai-copilot", "note": "Auto-verified during pre-issuance automation"},
                    )
                    verified_count += 1
                except httpx.HTTPError:
                    pass
        pending_reqs = [r for r in reqs if r.get("status") not in ("Verified", "Waived")]
        if verified_count:
            completed_steps.append(f"{verified_count} requirement(s) verified")
        elif pending_reqs:
            completed_steps.append(f"{len(pending_reqs)} requirement(s) still need to be verified")
        else:
            completed_steps.append("All requirements already cleared")
    except httpx.HTTPError as e:
        completed_steps.append(f"Requirements check: {e}")

    # Step 2: Run compliance screening
    try:
        comp_res = await ctx.client.post(ctx.tsvc(f"/policies/{policy_id}/compliance/run"))
        comp_res.raise_for_status()
        checks = comp_res.json()
        completed_steps.append(f"Compliance screening completed ({len(checks)} checks)")

        # Clear any flagged checks
        cleared_count = 0
        for check in checks:
            if is_demo() and check.get("status") in ("Flagged", "Failed"):
                try:
                    await ctx.client.post(
                        ctx.tsvc(f"/compliance/{check['id']}/clear"),
                        json={"cleared_by": "ai-copilot", "note": "Auto-cleared during pre-issuance automation"},
                    )
                    cleared_count += 1
                except httpx.HTTPError:
                    pass
        if cleared_count:
            completed_steps.append(f"{cleared_count} compliance flag(s) cleared")
        elif not is_demo() and any(c.get("status") in ("Flagged", "Failed") for c in checks):
            completed_steps.append("Flagged compliance checks need a compliance officer's review")
    except httpx.HTTPError as e:
        completed_steps.append(f"Compliance: {e}")

    # Now fetch updated readiness
    try:
        ready_res = await ctx.client.get(ctx.tsvc(f"/policies/{policy_id}/pre-issuance"))
        ready_res.raise_for_status()
        readiness = ready_res.json()
    except httpx.HTTPError:
        readiness = {"ready_to_issue": False, "blockers": ["Could not fetch readiness"]}

    ready = readiness.get("ready_to_issue", False)
    steps_summary = "\n".join(f"  ✓ {s}" for s in completed_steps)

    if ready:
        message = (
            f"Pre-issuance verification for **{case.get('caseNumber')}** completed ✅\n\n"
            f"Steps completed:\n{steps_summary}\n\n"
            f"**All gates are cleared — the policy is ready to issue!**"
        )
    else:
        blockers = readiness.get("blockers", [])
        warnings = readiness.get("warnings", [])
        message = (
            f"Pre-issuance verification for **{case.get('caseNumber')}** completed:\n\n"
            f"Steps completed:\n{steps_summary}\n\n"
        )
        if blockers:
            message += f"⚠️ Remaining blockers: {', '.join(blockers)}\n"
        if warnings and is_demo():
            message += f"ℹ️ Demo warnings (will be bypassed): {'; '.join(warnings)}\n"
        if is_demo():
            message += "\n**Ready to issue** (demo mode allows bypass of warnings)."
        else:
            message += "\n**Not ready to issue yet** — complete the remaining items above, then run verification again."

    qa = []
    if ready or is_demo():
        qa.append({"label": "Issue Policy Now", "actionType": "submit",
                   "payload": f"Issue the policy for case {case.get('caseNumber')}"})
    qa.append({"label": "View Readiness", "actionType": "submit",
               "payload": f"Check pre-issuance status for case {case.get('caseNumber')}"})

    return {
        "success": True,
        "message": message,
        "readiness": readiness,
        "policy_id": policy_id,
        "completed_steps": completed_steps,
        "last_action": _action("run_pre_issuance_verification", "case", case_id,
                               "policy-issuance", f"Pre-issuance verified for {case.get('caseNumber')}"),
        "quick_actions": qa,
    }


@handles("issue_policy")
async def _issue_policy(args: dict, ctx: Ctx) -> dict:
    """Step 6c — Draft the policy contract: assign a policy number, generate
    documents, compute the premium, and move to PendingPayment."""
    case = await _issuance_case(args, ctx)
    case_id = _case_id(case)

    policy = await _resolve_policy_for_case(ctx, case)
    if not policy:
        return {
            "success": False,
            "message": f"No policy found for case **{case.get('caseNumber')}**.",
        }

    policy_id = policy.get("id")
    current_status = (policy.get("status") or "").replace(" ", "")

    # If already PendingPayment, skip to payment
    if current_status.upper() in ("PENDINGPAYMENT",):
        return {
            "success": True,
            "message": f"Policy for **{case.get('caseNumber')}** is already in **Pending Payment** status. Confirm payment to activate coverage.",
            "policy_id": policy_id,
            "quick_actions": [
                {"label": "Confirm Payment", "actionType": "submit",
                 "payload": f"Confirm payment for case {case.get('caseNumber')}"},
            ],
        }

    # If already Active, report it
    if current_status.upper() == "ACTIVE":
        return {
            "success": True,
            "message": f"Policy for **{case.get('caseNumber')}** is already **Active**!",
            "policy_id": policy_id,
            "navigate": {"route": "policy-management/post-issuance", "entity_id": "", "highlight": False, "embed": True},
            "quick_actions": [
                {"label": "View Active Policy", "actionType": "submit",
                 "payload": f"Show me the active policy status for case {case.get('caseNumber')}"},
            ],
        }

    return {
        "__client_execute__": True,
        "kind": "client_execute",
        "tool_call": {
            "name": "issue_policy",
            "args": {"case_id": case_id, "policy": policy, "case_number": case.get('caseNumber')}
        }
    }


@handles("confirm_policy_payment")
async def _confirm_policy_payment(args: dict, ctx: Ctx) -> dict:
    """Step 6d — Confirm the first premium payment, activating coverage.
    Policy moves PendingPayment → Active, cases are closed, customer promoted
    to Policyholder."""
    case = await _issuance_case(args, ctx)
    case_id = _case_id(case)

    policy = await _resolve_policy_for_case(ctx, case)
    if not policy:
        return {
            "success": False,
            "message": f"No policy found for case **{case.get('caseNumber')}**.",
        }

    policy_id = policy.get("id")
    current_status = (policy.get("status") or "").replace(" ", "")

    # Realized IPP is the proposal's upfront receipt, not proof that the final
    # premium schedule is settled. Only the schedule can rule out a balance.
    if case.get("ipp_status") == "Realized" and current_status.upper() != "ACTIVE":
        receipt_res = await ctx.client.get(ctx.tsvc(f"/policies/{policy_id}/payments/prepaid"))
        receipt_res.raise_for_status()
        receipt = receipt_res.json()
        if receipt.get("settled"):
            return {
                "success": True, "skipped": True,
                "result": {"status": "skipped", "reason": "already_paid"},
                "message": f"The first-premium schedule for **{case.get('caseNumber')}** is fully settled. No further payment is due; check policy activation status.",
                "quick_actions": [{"label": "Check Policy Status", "actionType": "submit", "payload": f"Show me the active policy status for case {case.get('caseNumber')}"}],
            }

    # If already Active
    if current_status.upper() == "ACTIVE":
        return {
            "success": True,
            "message": f"Policy for **{case.get('caseNumber')}** is already **Active**!",
            "policy_id": policy_id,
            "navigate": {"route": "policy-management/post-issuance", "entity_id": "", "highlight": False, "embed": True},
            "quick_actions": [
                {"label": "View Active Policy", "actionType": "submit",
                 "payload": f"Show me the active policy status for case {case.get('caseNumber')}"},
                {"label": "Open Post-Issuance", "actionType": "embed", "payload": "policy-management/post-issuance"},
            ],
        }

    return {
        "__client_execute__": True,
        "kind": "client_execute",
        "tool_call": {
            "name": "confirm_policy_payment",
            "args": {"case_id": case_id, "policy": policy, "case_number": case.get('caseNumber')}
        }
    }


@handles("get_active_policy_status")
async def _get_active_policy_status(args: dict, ctx: Ctx) -> dict:
    """Step 7 — Verify that the policy is now Active and visible in the
    post-issuance section. Shows key coverage details."""
    case = await _resolve_case(args, ctx)
    case_id = _case_id(case)

    policy = await _resolve_policy_for_case(ctx, case)
    if not policy:
        return {
            "success": False,
            "message": f"No policy found for case **{case.get('caseNumber')}**.",
        }

    policy_id = policy.get("id")

    # Fetch full policy detail
    try:
        res = await ctx.client.get(ctx.tsvc(f"/policies/{policy_id}"))
        res.raise_for_status()
        detail = res.json()
    except httpx.HTTPError:
        return {"success": False, "error": "Could not fetch policy details."}

    status = detail.get("status", "Unknown")
    customer_name = detail.get("customer_name", "—")
    policy_number = detail.get("policy_number", "—")
    post_issuance_route = f"post-issuance/{policy_id}"

    if status.upper() == "ACTIVE":
        docs = detail.get("documents", [])
        doc_list = "\n".join(f"  - {d.get('document_name')}" for d in docs[:5]) if docs else "  - No documents yet"

        message = (
            f"✅ Policy **{policy_number}** for **{customer_name}** is **Active**!\n\n"
            f"- Product: {detail.get('product_name')}\n"
            f"- Coverage: PKR {detail.get('coverage_amount', 0):,.0f}\n"
            f"- Effective: {detail.get('effective_date')}\n"
            f"- Expiry: {detail.get('expiry_date')}\n"
            f"- Delivery Date: {detail.get('delivery_date', '—')}\n"
            f"- Free-Look Ends: {detail.get('free_look_end_date', '—')}\n"
            f"- Nominee: {detail.get('nominee_name', '—')}\n\n"
            f"Documents:\n{doc_list}\n\n"
            f"This policy is now in the **Post-Issuance** management section, where you can manage "
            f"the free-look period, onboarding, premium collection, and more."
        )
    else:
        message = (
            f"Policy **{policy_number}** for **{customer_name}** is currently **{status}**.\n"
            f"It will appear in the post-issuance section once it becomes Active."
        )

    qa = [
        {"label": "Open Post-Issuance Detail", "actionType": "embed", "payload": post_issuance_route},
        {"label": "Open Post-Issuance List", "actionType": "embed", "payload": "policy-management/post-issuance"},
    ]
    if status.upper() != "ACTIVE":
        qa.insert(0, {"label": "Confirm Payment", "actionType": "submit",
                       "payload": f"Confirm payment for case {case.get('caseNumber')}"})

    return {
        "success": True,
        "message": message,
        "policy_detail": detail,
        "policy_id": policy_id,
        "navigate": {"route": post_issuance_route, "entity_id": "", "highlight": False, "embed": True},
        "quick_actions": qa,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Workflow guidance & demo data
# ═══════════════════════════════════════════════════════════════════════════

_STAGES: list[tuple[tuple[str, ...], str, str, list[dict]]] = [
    (
        ("customer added", "added customer", "new customer", "registered", "customer created"),
        "customer",
        "Customer registered. Next: open an underwriting case so they can be evaluated.",
        [
            {"label": "Create case now", "actionType": "submit", "payload": "Create an underwriting case for the customer"},
            {"label": "Add another customer", "actionType": "submit", "payload": "Add another customer"},
            {"label": "View leads", "actionType": "navigate", "payload": "admin/leads"},
        ],
    ),
    (
        ("case created", "case opened", "have a case", "case ready"),
        "case",
        "Case opened. Next: create the proposal that defines product, coverage and term.",
        [
            {"label": "Create proposal now", "actionType": "submit", "payload": "Create a proposal for the customer"},
            {"label": "Assign underwriter", "actionType": "submit", "payload": "Assign this case to an underwriter"},
            {"label": "View case", "actionType": "navigate", "payload": "cases"},
        ],
    ),
    (
        ("proposal created", "policy created", "proposal ready", "policy ready"),
        "proposal",
        "Proposal created. Next: start the 5-gate Pre-Underwriting verification (Gate 1: E-Application).",
        [
            {"label": "1. Generate E-App Link (Gate 1)", "actionType": "submit", "payload": "Generate e-application link for this case"},
            {"label": "Check Pre-Underwriting Status", "actionType": "submit", "payload": "Check pre-underwriting status"},
            {"label": "View proposal", "actionType": "navigate", "payload": "proposal"},
        ],
    ),
    (
        ("gates cleared", "pre-underwriting cleared", "pre-underwriting complete", "preunderwriting done", "gates ready"),
        "pre_underwriting",
        "Pre-underwriting gates cleared. Next: run the AI risk assessment.",
        [
            {"label": "Run risk assessment", "actionType": "submit", "payload": "Run risk assessment"},
            {"label": "View case detail", "actionType": "navigate", "payload": "underwriting"},
        ],
    ),
    (
        ("documents uploaded", "document uploaded", "docs complete", "documents complete"),
        "documents",
        "Documents are in. Next: verify pre-underwriting gates and run the risk assessment.",
        [
            {"label": "Check Gate Status", "actionType": "submit", "payload": "Check pre-underwriting status for this case"},
            {"label": "Run risk assessment", "actionType": "submit", "payload": "Run risk assessment"},
            {"label": "View artifacts", "actionType": "navigate", "payload": "artifacts"},
        ],
    ),
    (
        ("assessment complete", "assessment done", "scores ready", "evaluation complete", "assessment triggered"),
        "assessment",
        "Assessment finished. Next: review the scores and move the case to Under Review.",
        [
            {"label": "Move to review", "actionType": "submit", "payload": "Update case status to Under Review"},
            {"label": "View results", "actionType": "navigate", "payload": "underwriting"},
        ],
    ),
    (
        ("under review", "ready for review", "reviewing"),
        "review",
        "Ready for a decision. Approve or decline based on the composite score.",
        [
            {"label": "Approve case", "actionType": "submit", "payload": "Approve the case"},
            {"label": "Decline case", "actionType": "submit", "payload": "Decline the case"},
            {"label": "Request documents", "actionType": "submit", "payload": "Request more documents"},
        ],
    ),
    (
        ("approved", "rejected", "declined", "decision made"),
        "close",
        "Decision recorded. Next: verify pre-issuance requirements and issue the policy.",
        [
            {"label": "Pre-Issuance Verification", "actionType": "submit", "payload": "Verify pre-issuance requirements for this case"},
            {"label": "Issue policy", "actionType": "submit", "payload": "Issue the policy"},
            {"label": "Start new application", "actionType": "submit", "payload": "Add a new customer"},
        ],
    ),
]

_DEFAULT_ACTIONS = [
    {"label": "Add individual", "actionType": "submit", "payload": "Add a new individual customer"},
    {"label": "Try demo data", "actionType": "submit", "payload": "Run the full workflow with demo data"},
    {"label": "View all cases", "actionType": "navigate", "payload": "underwriting"},
]


@handles("get_workflow_recommendation")
async def _get_workflow_recommendation(args: dict, ctx: Ctx) -> dict:
    if args.get("case_number") or args.get("cnic") or args.get("applicant_name"):
        try:
            case = await _resolve_case(args, ctx)
        except LookupError:
            case = None
        if case:
            state = application_state(case)
            nxt = state["next_action"]
            msg = f"**{case.get('caseNumber')}** is at **{state['stage']}**."
            msg += "".join(f"\n- {b}" for b in state["blockers"])
            msg += f"\n\nNext: **{nxt['label']}**." if nxt else "\n\nNothing further is required."
            return {"success": True, "workflow_stage": state["stage"], "state": state, "recommendation": msg,
                    "message": msg, "source": "application_state",
                    "quick_actions": [{k: a[k] for k in ("label", "actionType", "payload")}
                                      for a in state["allowed_actions"][:4]]}
    context = (args.get("action_context") or "").lower()
    for keywords, stage, recommendation, actions in _STAGES:
        if any(k in context for k in keywords):
            return {
                "success": True,
                "workflow_stage": stage,
                "recommendation": recommendation,
                "message": recommendation,
                "quick_actions": actions,
            }
    return {
        "success": True,
        "workflow_stage": None,
        "recommendation": "Tell me where you are — added a customer, opened a case, ran an assessment — and I'll take the next step.",
        "message": "Tell me where you are in the process and I'll take the next step.",
        "quick_actions": _DEFAULT_ACTIONS,
    }


_FIRST_NAMES = ["Ahmed", "Sara", "Fatima", "Hassan", "Aisha", "Muhammad", "Zainab", "Ali", "Bilal", "Hina"]
_LAST_NAMES = ["Khan", "Ahmed", "Hassan", "Shah", "Malik", "Ali", "Hussain", "Iqbal", "Raza"]
_OCCUPATIONS = ["Software Engineer", "Doctor", "Teacher", "Bank Manager", "Accountant", "Architect", "Consultant"]


# Demo customers get a real, reachable inbox: plus-addresses of the demo mailbox named after the customer
# (Hassan Baig → working.nouman.ejaz+hassanbaig@gmail.com) — the same rule as the portal's "Fill demo data".
DEMO_CUSTOMER_INBOX = "working.nouman.ejaz@gmail.com"


def demo_customer_email(first: str, last: str) -> str:
    local, domain = DEMO_CUSTOMER_INBOX.split("@")
    tag = "".join(ch for ch in f"{first}{last}".lower() if ch.isalnum())
    return f"{local}+{tag}@{domain}"


def _demo_customer() -> dict:
    year = random.randint(1975, 2003)
    first, last = random.choice(_FIRST_NAMES), random.choice(_LAST_NAMES)
    return {
        "first_name": first,
        "last_name": last,
        "email": demo_customer_email(first, last),
        "cnic": f"{random.randint(10000, 99999)}-{random.randint(1000000, 9999999)}-{random.randint(1, 9)}",
        "date_of_birth": f"{year}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}",
        "gender": random.choice(["Male", "Female"]),
        "occupation": random.choice(_OCCUPATIONS),
        "declared_income": random.randrange(400_000, 3_000_000, 50_000),
        "is_smoker": random.random() < 0.25,
        "height_cm": random.randint(155, 190),
        "weight_kg": random.randint(55, 95),
        "_birth_year": year,
    }


_FAMILY_SURNAMES = ["Smith", "Anderson", "Rizvi", "Chaudhry", "Bukhari", "Farooq", "Siddiqui", "Qureshi"]
_MALE_NAMES = ["Ahmed", "Hassan", "Muhammad", "Ali", "Bilal"]
_FEMALE_NAMES = ["Sara", "Fatima", "Aisha", "Zainab", "Hina"]
_RELATIONSHIP_OCCUPATIONS = {
    "Spouse": ["Doctor", "Teacher", "Homemaker", "Consultant", "Accountant"],
    "Child": ["Student"],
    "Parent": ["Retired", "Pensioner"],
}


def _demo_family_group() -> tuple[str, list[dict]]:
    """A fresh, randomly-varied demo family every call — never the same
    name/CNIC twice, unlike an LLM asked to 'make something up' which tends
    to repeat the same plausible-sounding example (e.g. "John Smith")."""
    surname = random.choice(_FAMILY_SURNAMES)
    used_cnics: set[str] = set()
    used_first_names: set[str] = set()

    def _cnic() -> str:
        while True:
            c = f"{random.randint(10000, 99999)}-{random.randint(1000000, 9999999)}-{random.randint(1, 9)}"
            if c not in used_cnics:
                used_cnics.add(c)
                return c

    def _first_name(gender: str) -> str:
        pool = _MALE_NAMES if gender == "Male" else _FEMALE_NAMES
        available = [n for n in pool if n not in used_first_names] or pool
        first = random.choice(available)
        used_first_names.add(first)
        return first

    def _member(relationship: str, gender: str, year_range: tuple[int, int]) -> dict:
        year = random.randint(*year_range)
        occupation = random.choice(_RELATIONSHIP_OCCUPATIONS.get(relationship, _OCCUPATIONS))
        return {
            "cnic": _cnic(),
            "name": f"{_first_name(gender)} {surname}",
            "dob": f"{year}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}",
            "gender": gender,
            "occupation": occupation,
            "declared_income": random.randrange(300_000, 2_500_000, 50_000) if relationship != "Child" else 0,
            "relationship": relationship,
            "is_smoker": random.random() < 0.2,
            "height_cm": random.randint(150, 190),
            "weight_kg": random.randint(45, 95),
        }

    self_gender = random.choice(["Male", "Female"])
    spouse_gender = "Female" if self_gender == "Male" else "Male"
    head = _member("Self", self_gender, (1975, 1995))
    head["is_insured"] = True
    # The spouse is fully insured about half the time — then they are underwritten after the head.
    spouse = _member("Spouse", spouse_gender, (1978, 1997))
    spouse["is_insured"] = random.random() < 0.5
    if not spouse["is_insured"]:
        spouse = {k: spouse[k] for k in ("relationship", "name", "dob", "gender", "is_insured")}
    members = [head, spouse]
    children = []
    if random.random() < 0.6:
        kid = _member("Child", random.choice(["Male", "Female"]), (2005, 2020))
        children.append({"relationship": "Child", "name": kid["name"], "dob": kid["dob"], "gender": kid["gender"], "is_insured": False})
    # The spouse takes half of the head's death benefit and the children split the rest; alone, the spouse takes it all.
    spouse["share_pct"] = 50.0 if children else 100.0
    for kid in children:
        kid["share_pct"] = 50.0 / len(children)
    members += children

    return f"The {surname} Family", members


async def _create_demo_proposal(ctx: Ctx, customer_id: str, age: int, income: float) -> Optional[dict]:
    """A Draft proposal on a real, active catalog plan that this demo customer
    qualifies for (age, term and income-multiple limits), so the demo goes
    through the same proposal steps as a form-registered customer. Returns the
    chosen terms, or None if no plan fits / the call fails — the caller then
    falls back to the plain demo result."""
    try:
        res = await ctx.client.get(ctx.tsvc("/insurance-plans"))
        res.raise_for_status()
        plans = res.json()
    except httpx.HTTPError:
        return None
    for p in plans if isinstance(plans, list) else []:
        if str(p.get("status")) != "Active" or str(p.get("category", "Individual")).lower() != "individual":
            continue
        if p.get("insurance_type") in ("GROUP_LIFE", "CHILD_EDUCATION_MARRIAGE"):
            continue  # need a group / a named dependent
        if not (p.get("entry_age_min", 0) <= age <= p.get("entry_age_max", 120)):
            continue
        t_min, t_max = int(p.get("term_min_years") or 1), int(p.get("term_max_years") or 30)
        term = min(max(10, t_min), t_max)
        if p.get("max_maturity_age") and age + term > p["max_maturity_age"]:
            term = int(p["max_maturity_age"]) - age
        if term < t_min:
            continue
        multiple = min(float(p.get("max_income_multiple") or 10), 10.0)
        coverage = int(min(income * multiple, 20_000_000) // 100_000 * 100_000)
        if coverage <= 0:
            continue
        try:
            r = await ctx.client.post(ctx.tsvc(f"/customers/{customer_id}/policies"), json={
                "plan_id": p.get("id"), "product_name": p.get("label"),
                "insurance_type": p.get("insurance_type"), "coverage_amount": coverage, "term_years": term,
            })
            r.raise_for_status()
        except httpx.HTTPError:
            continue
        return {"plan": p.get("label"), "coverage": coverage, "term": term}
    return None


@handles("quick_start_workflow")
async def _quick_start_workflow(args: dict, ctx: Ctx) -> dict:
    agent, error = await _resolve_lead_agent(args, ctx)
    if error:
        return error

    demo = _demo_customer()
    if args.get("acquisition_source_id"):
        demo["acquisition_source_id"] = args["acquisition_source_id"]
    if args.get("applicant_name"):
        parts = args["applicant_name"].strip().split(maxsplit=1)
        demo["first_name"] = parts[0]
        demo["last_name"] = parts[1] if len(parts) > 1 else parts[0]

    birth_year = demo.pop("_birth_year")
    demo["assigned_agent_id"] = agent.get("id") if agent else None

    # The demo person's CNIC is random, but "random" is not "unused": draw again if it is already registered, so
    # demo data can never fail with — or silently reuse — somebody else's CNIC.
    for attempt in range(8):
        cust_res = await ctx.client.post(ctx.tsvc("/customers"), json=_customer_payload(demo))
        if cust_res.status_code != 409:
            break
        fresh = _demo_customer()
        demo["cnic"], demo["date_of_birth"], birth_year = fresh["cnic"], fresh["date_of_birth"], fresh["_birth_year"]
    cust_res.raise_for_status()
    customer = cust_res.json()

    name = f"{demo['first_name']} {demo['last_name']}"
    profile = (
        f"**{name}**\n"
        f"- CNIC: {demo['cnic']}\n"
        f"- Age: {date.today().year - birth_year}\n"
        f"- Occupation: {demo['occupation']}\n"
        f"- Declared income: PKR {demo['declared_income']:,}\n"
        f"- Agent: {agent.get('full_name') if agent else 'Unassigned'}"
    )

    if not args.get("full_journey"):
        proposal = await _create_demo_proposal(
            ctx, customer["id"], date.today().year - birth_year, float(demo["declared_income"])
        )
        if proposal:
            # Same route as a customer registered through the form: the browser
            # now takes the proposal through its steps (Draft → Submitted → Under
            # Review → Send to Underwriting) and then offers the underwriting paths.
            return {
                "success": True,
                "message": (
                    f"Demo applicant created.\n\n{profile}\n"
                    f"- Proposal: {proposal['plan']}, PKR {proposal['coverage']:,} over {proposal['term']} years (Draft)\n\n"
                    "The proposal steps appear automatically below — do NOT describe or list next steps yourself, "
                    "just acknowledge in one short sentence."
                ),
                "demo_customer": customer,
                "proposal_journey": {"customer_id": customer["id"], "name": name},
                "last_action": _action("quick_start_workflow", "customer", demo["cnic"],
                                       build_route("admin/leads", demo["cnic"]), f"Demo customer {name} created"),
            }
        return {
            "success": True,
            "message": f"Demo applicant created.\n\n{profile}\n\nNext: run the autonomous journey, or step through manually.",
            "demo_customer": customer,
            "last_action": _action("quick_start_workflow", "customer", demo["cnic"],
                                   build_route("admin/leads", demo["cnic"]), f"Demo customer {name} created"),
            "quick_actions": [
                {"label": "Run autonomous journey", "actionType": "submit",
                 "payload": f"Start the underwriting journey for CNIC {demo['cnic']}"},
                {"label": "Create case (manual)", "actionType": "submit",
                 "payload": f"Create an underwriting case for CNIC {demo['cnic']}"},
                {"label": "View lead", "actionType": "navigate", "payload": build_route("admin/leads", demo["cnic"])},
            ],
        }

    # full_journey — chain case + proposal + pre-underwriting clearance
    steps = [f"Registered {name}"]

    case_res = await ctx.client.post(ctx.tsvc("/cases"), json={
        "customer_id": customer["id"], "caseType": "Underwriting",
        "priorityLevel": "Normal", "sourceChannel": "Online",
    })
    case_res.raise_for_status()
    case = case_res.json()
    case_id = case.get("caseld") or case.get("id")
    case_no = case.get("caseNumber")
    steps.append(f"Opened case {case_no}")

    coverage = min(demo["declared_income"] * 10, 20_000_000)
    policy_res = await ctx.client.post(ctx.tsvc(f"/customers/{customer['id']}/policies"), json={
        "product_name": "Term Life Plus", "insurance_type": "TERM_LIFE",
        "coverage_amount": coverage, "term_years": 15,
    })
    policy_res.raise_for_status()
    steps.append(f"Created proposal — PKR {coverage:,} over 15 years")

    # Clear 5 Pre-Underwriting Gates
    try:
        await _run_pre_underwriting_clearance({"case_number": case_no}, ctx)
        steps.append("Cleared all 5 Pre-Underwriting Gates (E-App, ACR, Compliance, History, Medical)")
    except Exception as e:
        steps.append(f"Pre-underwriting auto-clearance note: {str(e)[:50]}")

    route = build_route("cases", case_id)
    return {
        "success": True,
        "message": (
            f"Demo journey set up.\n\n{profile}\n\n"
            + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
            + "\n\nNext: run the risk assessment."
        ),
        "demo_customer": customer,
        "case_id": case_id,
        "last_action": _action("quick_start_workflow", "case", case_id, route, f"Demo case {case_no} ready"),
        "quick_actions": [
            {"label": "Run risk assessment", "actionType": "submit",
             "payload": f"Run risk assessment for case {case_no}"},
            {"label": "Check Pre-Underwriting Status", "actionType": "submit",
             "payload": f"Check pre-underwriting status for case {case_no}"},
            {"label": "View case", "actionType": "embed", "payload": f"case/{case_id}"},
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Dispatch
# ═══════════════════════════════════════════════════════════════════════════

# ── Requirements that are already satisfied are skipped, not asked again ─────────────────────────────
# Each gate tool's own reply names the next gate in a fixed order. For a family member some requirements
# are already ticked (the head's Agent report and premium cover an insured spouse), so after a gate is
# done the next step has to be the first requirement that is genuinely still open — and the ones passed
# over are said out loud.

_GATE_ORDER = [
    # (status key, number in the 6-step checklist, name, satisfied statuses, chip label, chip prompt)
    ("e_application", 2, "Customer E-Application", ("Verified",), "Generate E-App Link", "Generate e-application link for case {no}"),
    ("acr", 3, "Agent's Confidential Report", ("Submitted",), "File ACR", "Submit agent confidential report for case {no}"),
    ("compliance", 4, "PEP & Sanctions Screening", ("Passed", "Cleared"), "Run PEP Check", "Run compliance screening for case {no}"),
    ("insurance_history", 5, "Insurance History Clearance", ("Clear", "Cleared"), "Run History Check", "Run insurance history check for case {no}"),
    ("medical_exam", 6, "Medical Examination", ("Completed", "Waived", "NotRequired"), "Assess Medical", "Assess medical examination for case {no}"),
]
_GATE_OF_TOOL = {
    "verify_e_application": "e_application", "submit_agent_confidential_report": "acr", "run_compliance_screening": "compliance",
    "run_insurance_history_check": "insurance_history", "assess_medical_examination": "medical_exam",
}


async def _skip_completed_gates(tool: str, result: dict, ctx: Ctx, args: dict) -> dict:
    """After a gate is done, point at the first requirement still open — and say which ones were already complete."""
    message = result.get("message") if isinstance(result, dict) else None
    if not message or not result.get("success", True):
        return result
    try:
        m = re.search(r"(?:APP|CASE)-\d{4}-[A-Z0-9]+", message) or re.search(r"(?:APP|CASE)-\d{4}-[A-Z0-9]+", str(args.get("case_number") or ""))
        case_no = m.group(0) if m else None
        if not case_no:
            return result
        case = await _resolve_case({"case_number": case_no}, ctx)
        detail = (await ctx.client.get(ctx.tsvc(f"/cases/{_case_id(case)}/detail"))).json()
        pre = detail.get("pre_underwriting_status") or {}
        keys = [g[0] for g in _GATE_ORDER]
        at = keys.index(_GATE_OF_TOOL[tool])
        done = lambda g: pre.get(g[0]) in g[3]
        if not done(_GATE_ORDER[at]):
            return result                                    # this gate isn't actually finished (e.g. only the link was sent)
        skipped, nxt = [], None
        for g in _GATE_ORDER[at + 1:]:
            if done(g):
                skipped.append(g)
            else:
                nxt = g
                break
        if not skipped and not result.get("already_done"):
            return result                                    # nothing was passed over — the tool's own pointer is right
        head = detail.get("family_head_case")
        shared = {"acr", "compliance"}
        why = (f" — recorded once for the whole family, on the head's case {head['case_number']}" if head
               else " — already recorded for the family" if len(detail.get("family_members") or []) > 1 and any(g[0] in shared for g in skipped) else "")
        passed = ", ".join(f"{g[1]} ({g[2]})" for g in skipped)
        note = (f"✅ Already complete, nothing to do for {'requirement' if len(skipped) == 1 else 'requirements'} {passed}{why}." if skipped else "")
        if nxt:
            tail = f"👉 **Next — requirement {nxt[1]} of 6:** {nxt[2]}."
            actions = [{"label": nxt[4], "actionType": "submit", "payload": nxt[5].format(no=case_no)}]
        else:
            tail = "👉 **All pre-underwriting requirements are complete.** The case is ready for AI underwriting."
            actions = [{"label": "Run AI Underwriting", "actionType": "submit", "payload": f"Run risk assessment for case {case_no}"}]
        actions.append({"label": "Check Gate Status", "actionType": "submit", "payload": f"Check pre-underwriting status for case {case_no}"})
        kept = re.sub(r"\n*👉 Next Gate:[^\n]*", "", message).rstrip()
        return {**result, "message": "\n\n".join(p for p in (kept, note, tail) if p), "quick_actions": actions}
    except Exception:
        return result                                        # never let a nicety break the gate that just succeeded


# ── A family is assessed together, after everyone insured has been underwritten ───────────────────────────────────
# Any reply that would offer "Run risk assessment" for one member of a family is changed here: while another insured
# member's requirements are still open it points at that member; once all are in, it offers the one assessment run
# for every insured member.
_RISK_ASK = re.compile(r"^\s*Run (?:AI )?risk assessment for case (\S+)", re.I)


async def _family_risk_chips(result: dict, ctx: Ctx) -> dict:
    actions = result.get("quick_actions") if isinstance(result, dict) else None
    if not actions:
        return result
    asks = [i for i, a in enumerate(actions) if isinstance(a, dict) and _RISK_ASK.match(str(a.get("payload") or ""))]
    if not asks:
        return result
    try:
        case_no = _RISK_ASK.match(actions[asks[0]]["payload"]).group(1)
        case = await _resolve_case({"case_number": case_no}, ctx)
        detail = (await ctx.client.get(ctx.tsvc(f"/cases/{_case_id(case)}/detail"))).json()
        members = detail.get("family_members") or []
        if len(members) < 2:
            return result
        waiting = []
        for m in members:
            if m.get("is_current"):
                continue
            other = (await ctx.client.get(ctx.tsvc(f"/cases/{m['case_id']}/detail"))).json()
            if not (other.get("pre_underwriting_status") or {}).get("is_ready"):
                waiting.append(m)
        waiting.sort(key=lambda m: 0 if re.fullmatch(r"self", str(m.get("relationship") or ""), re.I) else 1)
        if waiting:
            nxt = waiting[0]
            chip = {"label": f"Underwrite {nxt['name']}", "actionType": "uw_requirements",
                    "payload": json.dumps({"caseId": nxt["case_id"], "caseNo": nxt["case_number"]})}
            note = (f"The risk assessment runs for all insured members together, once everyone's underwriting is in — "
                    f"**{nxt['name']}** is next.")
        else:
            chip = {"label": "Run risk assessment — all insured members", "actionType": "family_assess", "payload": "{}"}
            note = "Every insured member's underwriting is complete — the risk assessment runs for all of them together."
        kept = [a for i, a in enumerate(actions) if i not in asks]
        out = {**result, "quick_actions": [chip, *kept]}
        if isinstance(out.get("message"), str):
            out["message"] = f"{out['message'].rstrip()}\n\n👉 {note}"
        return out
    except Exception:
        return result                                        # never let a nicety break the step that just succeeded


async def _execute_tool_once(name: str, args: dict[str, Any], ctx: ExecCtx) -> dict[str, Any]:
    handler = _HANDLERS.get(name)
    if handler is None:
        return {"success": False, "error": f"Unknown function: {name}"}

    from customer_availability import coming_soon_result
    unavailable = coming_soon_result(name)
    if unavailable:
        return unavailable

    # run_risk_assessment fans out to the risk engine's 3-LLM-call pipeline,
    # and add_family_group / add_organization run concurrent risk engine calls
    # for all members. Give them real headroom.
    timeout = 180.0 if name in ("run_risk_assessment", "add_family_group", "add_organization") else 60.0

    try:
        # One pooled client for the whole process rather than a fresh one (and
        # a fresh connection pool) per tool call. An autonomous journey makes
        # 15+ calls and used to pay TCP setup on every one of them.
        #
        # Headers are per-call, not per-client, because auth differs by caller;
        # timeout likewise, because the risk-engine path needs far more headroom
        # than a list endpoint.
        client = await _shared_client()
        scoped = Ctx(
            client=_ScopedClient(client, headers=ctx.headers, timeout=timeout),
            tenant_id=ctx.effective_tenant_id,
            exec_ctx=ctx,
        )
        result = await handler(strip_demo_args(args), scoped)
        if name in _GATE_OF_TOOL:
            result = await _skip_completed_gates(name, result, scoped, args)
        result = await _family_risk_chips(result, scoped)
        return result
    except PrerequisiteMissing as exc:
        return {"success": False, "error": str(exc), "error_code": "prerequisite_missing", "retryable": False,
                "quick_actions": [{"label": "Open Proposals", "actionType": "navigate", "payload": "proposal"}]}
    except ChoiceNeeded as exc:
        # A "couldn't find it, but here's what does exist" path — offered as
        # chips instead of a dead-end string the user has to retype from.
        return {"success": False, "error": str(exc), "error_code": "choice_needed", "retryable": False,
                "needs_user_input": True, "quick_actions": exc.quick_actions}
    except LookupError as exc:
        # Expected "couldn't find it" paths — surfaced verbatim so the model can
        # relay a useful sentence instead of an HTTP trace.
        return {"success": False, "error": str(exc), "error_code": "not_found", "retryable": False,
                "needs_user_input": True}
    except GraphInterrupt:
        # Allow LangGraph interrupts to bubble up and pause execution
        raise
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code in (401, 403):
            return {
                "success": False,
                "error": "Currently, you have no access to do this, ask your manager.",
                "error_code": "forbidden", "retryable": False,
            }
        detail = None
        try:
            detail = exc.response.json().get("detail")
        except Exception:
            pass
        error_code = {404: "not_found", 409: "conflict", 410: "expired", 422: "validation"}.get(
            code, "service_unavailable" if code >= 500 else "rejected")
        out = {"success": False, "error": _readable_detail(detail) or str(exc), "error_code": error_code,
               "retryable": code >= 500, "needs_user_input": code in (400, 422)}
        if isinstance(detail, dict) and detail.get("code") == "UNDERWRITERS_NOT_ASSIGNED":
            # A pre-underwriting gate waits for both underwriters: offer the assignment instead of a retry.
            ref = next((args[k] for k in ("case_number", "case_id", "cnic", "applicant_name") if args.get(k)), "")
            out["quick_actions"] = [{"label": f"Assign {t.title()} Underwriter", "actionType": "submit",
                                     "payload": f"Assign the {t.lower()} review of case {ref}".rstrip()}
                                    for t in detail.get("missing_tracks") or ()]
        return out
    except httpx.TimeoutException:
        # The request may have reached the service and still be running, so a
        # mutation's outcome is unknown — re-read state before any retry.
        return {"success": False, "error": "The platform took too long to respond.",
                "error_code": "timeout", "retryable": True, "outcome_unknown": True}
    except httpx.RequestError:
        return {"success": False, "error": "The platform service is unreachable right now.",
                "error_code": "unreachable", "retryable": True}
    except Exception as exc:
        return {"success": False, "error": str(exc), "error_code": "internal", "retryable": False}


async def execute_tool(name: str, args: dict[str, Any], ctx: ExecCtx) -> dict[str, Any]:
    """One auditable execution path with bounded *read-only* recovery.

    Mutations are never replayed automatically after a request was sent. Their
    owning services keep existing idempotency checks; unknown outcomes require
    live state verification via operations.py before any retry.
    """
    import time
    from permission import MUTATING_TOOLS, is_role_allowed
    from skills.telemetry import emit
    from skills.executor import recovery
    from tools import ALL_TOOLS
    public = any(t.name == name for t in ALL_TOOLS)
    if public and not is_role_allowed(name, ctx.role, ctx.platform):
        emit("denied", capability=name, role=ctx.role, outcome="forbidden")
        return {"success": False, "error_code": "forbidden", "retryable": False,
                "error": "This action requires an authorized colleague in the owning workspace."}
    started = time.monotonic()
    mutating = name in MUTATING_TOOLS
    # Only registered reads may retry; hidden helpers/journeys are not assumed read-only.
    attempts = 2 if public and not mutating and name not in {"get_capability_schema", "search_capabilities"} else 1
    for attempt in range(attempts):
        result = await _execute_tool_once(name, args, ctx)
        action = recovery(result, mutating)
        emit("execution", capability=name, role=ctx.role, duration_ms=(time.monotonic() - started) * 1000,
             attempt=attempt + 1, outcome="confirmed" if result.get("success") is True else result.get("error_code", "unconfirmed"),
             recovery=action)
        if action != "bounded_read_retry" or attempt + 1 == attempts:
            if result.get("success") is False:
                result = {**result, "recovery_action": action}
            return result
        await asyncio.sleep(0.15 * (attempt + 1))
    raise AssertionError("unreachable")


def _readable_detail(detail) -> Optional[str]:
    """Flatten FastAPI/Pydantic error details into a plain sentence. Their raw
    422 body is a list of {type, loc, msg, ...} dicts — dumping that straight
    into the chat is exactly the noise we want to avoid."""
    if detail is None:
        return None
    if isinstance(detail, str):
        return detail
    if isinstance(detail, dict) and isinstance(detail.get("message"), str):
        return detail["message"]          # {code, message} refusals (case hold, unassigned underwriters)
    if isinstance(detail, list):
        msgs = []
        for d in detail:
            if isinstance(d, dict):
                msg = (d.get("msg") or "").replace("Value error, ", "").strip()
                msgs.append(msg or str(d))
            else:
                msgs.append(str(d))
        return "; ".join(m for m in msgs if m)
    return str(detail)
@handles("bulk_underwriting_journey")
async def _bulk_underwriting_journey(args: dict, ctx: Ctx) -> dict:
    cnics = args.get("cnics", [])
    if not cnics:
        return {"success": False, "error": "No CNICs provided for bulk processing."}

    return {
        "__client_execute__": True,
        "kind": "client_execute",
        "tool_call": {
            "name": "bulk_underwriting_journey", 
            "args": {"cnics": cnics}
        }
    }


# ═══════════════════════════════════════════════════════════════════════════
# Rules engine — versioned underwriting governance
#
# All of this is backed by tenant-service/routers/rules.py. Rule sets are
# addressed by their dotted code (medical.nml_grid) rather than a UUID,
# because that is what a human says and what the model will echo back.
# ═══════════════════════════════════════════════════════════════════════════

def _rules(ctx: Ctx, path: str) -> str:
    return f"{TENANT_SERVICE_URL}/tenants/{ctx.tenant_id}/rules{path}"


def _parse_json_arg(raw: Any, field: str) -> Any:
    """Tool args carrying JSON arrive as strings (the model writes them into a
    string field). Accept both a real object and a string, and fence-strip the
    ```json blocks the model sometimes wraps them in."""
    if raw in (None, ""):
        return None
    if not isinstance(raw, str):
        return raw
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise LookupError(f"{field} isn't valid JSON: {exc.msg}") from exc


async def _find_rule_set(ctx: Ctx, code: str) -> dict:
    res = await ctx.client.get(_rules(ctx, "/sets"))
    res.raise_for_status()
    sets = res.json()
    needle = (code or "").strip().lower()
    match = next(
        (s for s in sets if (s.get("rule_code") or s.get("code") or "").lower() == needle),
        None,
    ) or next(
        (s for s in sets if needle and needle in (s.get("name") or "").lower()),
        None,
    )
    if not match:
        if not sets:
            raise LookupError('No rule set "' + str(code) + '" — the catalogue is empty.')
        raise ChoiceNeeded(
            f'No rule set "{code}". Which one did you mean?',
            quick_actions=[
                {"label": f"{s.get('rule_code') or s.get('code')} — {s.get('name') or ''}".rstrip(" —"),
                 "actionType": "submit", "payload": s.get("rule_code") or s.get("code")}
                for s in sorted(sets, key=lambda s: s.get("rule_code") or s.get("code") or "")[:8]
            ],
        )
    return match


async def _rule_set_detail(ctx: Ctx, code: str) -> tuple[dict, dict]:
    rs = await _find_rule_set(ctx, code)
    res = await ctx.client.get(_rules(ctx, f"/sets/{rs['id']}"))
    res.raise_for_status()
    return rs, res.json()


def _versions(detail: dict) -> list[dict]:
    return detail.get("versions") or []


def _version_with_status(detail: dict, status: str) -> Optional[dict]:
    return next((v for v in _versions(detail) if (v.get("status") or "").upper() == status), None)


@handles("list_rule_categories")
async def _list_rule_categories(args: dict, ctx: Ctx) -> dict:
    res = await ctx.client.get(_rules(ctx, "/categories"))
    res.raise_for_status()
    cats = res.json()
    if not cats:
        return {"success": True, "message": "No rule categories are set up yet.", "categories": []}

    lines = []
    for c in cats:
        subs = c.get("subcategories") or []
        lines.append(f"- **{c.get('name')}** (`{c.get('code')}`) — {len(subs)} subcategor(ies)")
        for s in subs[:4]:
            profiles = s.get("eligibility_profiles") or []
            channels = ", ".join(p.get("channel_code", "") for p in profiles) or "no channels"
            lines.append(f"    - {s.get('name')} (`{s.get('code')}`) — {channels}")
    return {
        "success": True,
        "message": f"{len(cats)} rule categor(ies):\n" + "\n".join(lines),
        "categories": cats,
        "quick_actions": [
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
            {"label": "List rule sets", "actionType": "submit", "payload": "List all rule sets"},
        ],
    }


@handles("list_rule_sets")
async def _list_rule_sets(args: dict, ctx: Ctx) -> dict:
    params = {}
    if args.get("category"):
        params["category"] = args["category"]
    if args.get("channel"):
        params["channel"] = args["channel"]
    res = await ctx.client.get(_rules(ctx, "/sets"), params=params or None)
    res.raise_for_status()
    rows = res.json()
    if not rows:
        return {"success": True, "message": "No rule sets match that.", "rule_sets": []}

    lines = "\n".join(
        f"- `{r.get('rule_code') or r.get('code')}` **{r.get('name')}** — "
        f"v{r.get('active_version_number') or '—'} "
        f"({r.get('active_version_status') or 'no active version'}), "
        f"{r.get('rule_count', 0)} rule(s)"
        for r in rows[:20]
    )
    return {
        "success": True,
        "message": f"{len(rows)} rule set(s):\n{lines}",
        "rule_sets": rows,
        "quick_actions": [
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


@handles("get_rule_set")
async def _get_rule_set(args: dict, ctx: Ctx) -> dict:
    rs, detail = await _rule_set_detail(ctx, args.get("rule_set_code", ""))
    versions = _versions(detail)
    active = _version_with_status(detail, "ACTIVE")
    draft = _version_with_status(detail, "DRAFT")

    lines = [f"**{detail.get('name')}** (`{detail.get('rule_code') or detail.get('code')}`)"]
    if detail.get("description"):
        lines.append(f"_{detail['description']}_")
    lines.append("")
    lines.append(f"| Version | Status | Rules | Effective |")
    lines.append("| :-- | :-- | --: | :-- |")
    for v in versions[:8]:
        lines.append(
            f"| v{v.get('version_number')} | {v.get('status')} | "
            f"{len(v.get('rules') or [])} | {v.get('effective_from') or '—'} |"
        )

    if active and active.get("rules"):
        lines.append("")
        lines.append(f"**Rules in the active version (v{active.get('version_number')}):**")
        for r in sorted(active["rules"], key=lambda x: x.get("priority", 999))[:15]:
            state = "" if r.get("is_active", True) else " _(inactive)_"
            lines.append(f"- `{r.get('rule_code')}` p{r.get('priority')} — {r.get('name')} → {r.get('action_outcome')}{state}")

    qa = [{"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"}]
    if draft:
        qa.insert(0, {
            "label": f"Deploy draft v{draft.get('version_number')}",
            "actionType": "submit",
            "payload": f"Deploy the draft version of rule set {detail.get('rule_code') or detail.get('code')}",
        })
    else:
        qa.insert(0, {
            "label": "Open a draft version",
            "actionType": "submit",
            "payload": f"Create a new draft version of rule set {detail.get('rule_code') or detail.get('code')}",
        })
    qa.append({
        "label": "Simulate this rule set",
        "actionType": "submit",
        "payload": f"Simulate rule set {detail.get('rule_code') or detail.get('code')} for a 45 year old with 5000000 sum assured",
    })

    return {
        "success": True,
        "message": "\n".join(lines),
        "rule_set": detail,
        "quick_actions": qa,
    }


def _format_evaluation(payload: dict) -> str:
    status = payload.get("status", "UNKNOWN")
    matched = payload.get("matched_rule_codes") or []
    outcome = payload.get("outcome_payload") or {}
    impacts = payload.get("final_impacts") or {}

    lines = [f"**Result: {status}**"]
    if matched:
        lines.append(f"Matched rule(s): {', '.join(f'`{m}`' for m in matched)}")
    if outcome.get("reason"):
        lines.append(f"> {outcome['reason']}")
    interesting = {k: v for k, v in impacts.items() if v not in (None, 0, 0.0, [], {})}
    if interesting:
        lines.append("")
        lines.append("Impacts:")
        for k, v in list(interesting.items())[:8]:
            lines.append(f"- {k.replace('_', ' ')}: **{v}**")
    if not matched and not outcome:
        lines.append("_No rule matched this context — the rulebook has nothing to say about it._")
    return "\n".join(lines)


@handles("evaluate_rule_set")
async def _evaluate_rule_set(args: dict, ctx: Ctx) -> dict:
    code = args.get("rule_set_code", "")
    context = _parse_json_arg(args.get("context_json"), "context_json") or {}
    if not isinstance(context, dict):
        return {"success": False, "error": "context_json must be a JSON object, e.g. {\"age\": 45}."}

    # Confirm the code resolves before posting, so a typo produces a helpful
    # "known codes are..." message rather than a bare 404 from the API.
    rs = await _find_rule_set(ctx, code)
    real_code = rs.get("rule_code") or rs.get("code")

    res = await ctx.client.post(
        _rules(ctx, "/evaluate"),
        json={"rule_set_code": real_code, "context": context, "actor": "AI Copilot"},
    )
    res.raise_for_status()
    payload = res.json()

    return {
        "success": True,
        "message": f"Simulated `{real_code}` with {json.dumps(context)}:\n\n" + _format_evaluation(payload),
        "evaluation": payload,
        "quick_actions": [
            {"label": "Open Simulator", "actionType": "navigate", "payload": "admin/rule-engine"},
            {"label": "View rule set", "actionType": "submit", "payload": f"Show rule set {real_code}"},
            {"label": "View audit log", "actionType": "submit", "payload": "Show the rule evaluation logs"},
        ],
    }


@handles("evaluate_rule_scope")
async def _evaluate_rule_scope(args: dict, ctx: Ctx) -> dict:
    context = _parse_json_arg(args.get("context_json"), "context_json") or {}
    subcategory = args.get("subcategory") or args.get("category")
    if not subcategory:
        res = await ctx.client.get(_rules(ctx, "/categories"))
        res.raise_for_status()
        cats = res.json()
        subs = [(s.get("code"), c.get("name"), s.get("name"))
                for c in cats for s in (c.get("subcategories") or [])]
        if not subs:
            return {"success": False, "error": "No rule categories are set up yet — nothing to evaluate."}
        return {
            "success": False,
            "error": "Which subcategory should I evaluate?",
            "quick_actions": [
                {"label": f"{cat_name} — {sub_name}", "actionType": "submit",
                 "payload": f"Evaluate rule scope {code}"}
                for code, cat_name, sub_name in subs[:8]
            ],
        }
    body = {"subcategory_code": subcategory, "context": context, "actor": "AI Copilot"}
    if args.get("channel"):
        body["channel_code"] = args["channel"]

    res = await ctx.client.post(_rules(ctx, "/evaluate-scope"), json=body)
    res.raise_for_status()
    payload = res.json()

    results = payload.get("results") or payload.get("evaluations") or []
    lines = [f"Evaluated **{len(results)}** rule set(s) in scope `{subcategory}`:"]
    for r in results[:10]:
        matched = ", ".join(r.get("matched_rule_codes") or []) or "no match"
        lines.append(f"- `{r.get('rule_set_code')}` → {r.get('status')} ({matched})")
    combined = payload.get("final_impacts") or payload.get("combined_impacts") or {}
    interesting = {k: v for k, v in combined.items() if v not in (None, 0, 0.0, [], {})}
    if interesting:
        lines.append("")
        lines.append("**Combined impacts:** " + ", ".join(f"{k.replace('_',' ')}=**{v}**" for k, v in list(interesting.items())[:8]))

    return {
        "success": True,
        "message": "\n".join(lines),
        "evaluation": payload,
        "quick_actions": [
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


@handles("get_rule_evaluation_logs")
async def _get_rule_evaluation_logs(args: dict, ctx: Ctx) -> dict:
    limit = min(int(args.get("limit") or 20), 50)
    res = await ctx.client.get(_rules(ctx, "/logs"), params={"limit": limit})
    res.raise_for_status()
    logs = res.json()
    if not logs:
        return {"success": True, "message": "No rule evaluations recorded yet.", "logs": []}

    lines = "\n".join(
        f"- `{l.get('rule_set_code')}` v{l.get('version_number') or '—'} → "
        f"{l.get('status') or '—'} "
        f"({', '.join(l.get('matched_rule_codes') or []) or 'no match'})"
        + (f" · {l.get('customer_cnic')}" if l.get("customer_cnic") else "")
        for l in logs[:15]
    )
    return {
        "success": True,
        "message": f"{len(logs)} recent rule evaluation(s):\n{lines}",
        "logs": logs,
        "quick_actions": [
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


@handles("create_rule_set")
async def _create_rule_set(args: dict, ctx: Ctx) -> dict:
    cats_res = await ctx.client.get(_rules(ctx, "/categories"))
    cats_res.raise_for_status()
    cats = cats_res.json()

    cat_code = (args.get("category_code") or "").upper()
    sub_code = (args.get("subcategory_code") or "").upper()
    category = next((c for c in cats if (c.get("code") or "").upper() == cat_code), None)
    if not category:
        known = ", ".join(c.get("code", "") for c in cats)
        return {"success": False, "error": f'No category "{args.get("category_code")}". Existing: {known}.'}

    subs = category.get("subcategories") or []
    sub = next((s for s in subs if (s.get("code") or "").upper() == sub_code), None)
    if not sub:
        known = ", ".join(s.get("code", "") for s in subs) or "none yet"
        return {"success": False, "error": f'No subcategory "{args.get("subcategory_code")}" under {cat_code}. Existing: {known}.'}

    body = {
        "rule_code": args.get("code"),
        "name": args.get("name"),
        "description": args.get("description") or "",
        "subcategory_id": sub["id"],
    }
    profiles = sub.get("eligibility_profiles") or []
    if args.get("channel_code"):
        prof = next((p for p in profiles if (p.get("channel_code") or "").upper() == args["channel_code"].upper()), None)
        if prof:
            body["eligibility_id"] = prof["id"]
    if not body.get("eligibility_id"):
        # The API requires eligibility_id unless scope_type is GLOBAL — without
        # this it 400s on every rule set that has no channel (either the
        # subcategory carries no eligibility profiles at all, or the user
        # deliberately chose "every channel").
        body["scope_type"] = "GLOBAL"

    res = await ctx.client.post(_rules(ctx, "/sets"), json=body)
    res.raise_for_status()
    created = res.json()
    code = created.get("rule_code") or args.get("code")

    return {
        "success": True,
        "message": (
            f"Created rule set **{args.get('name')}** (`{code}`) under {cat_code} / {sub_code}. "
            "It has an empty DRAFT version — add rules to it, then deploy."
        ),
        "rule_set": created,
        "last_action": _action("create_rule_set", "rule_set", str(created.get("id", "")),
                               "admin/rule-engine", f"Rule set {code} created"),
        "quick_actions": [
            {"label": "Add a rule", "actionType": "submit", "payload": f"Add a rule to rule set {code}"},
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


@handles("create_rule_version")
async def _create_rule_version(args: dict, ctx: Ctx) -> dict:
    rs, detail = await _rule_set_detail(ctx, args.get("rule_set_code", ""))
    code = detail.get("rule_code") or detail.get("code")

    existing_draft = _version_with_status(detail, "DRAFT")
    if existing_draft:
        return {
            "success": True,
            "message": (
                f"`{code}` already has a DRAFT — v{existing_draft.get('version_number')} "
                f"with {len(existing_draft.get('rules') or [])} rule(s). Edit that one rather than opening another."
            ),
            "version": existing_draft,
            "quick_actions": [
                {"label": "Add a rule", "actionType": "submit", "payload": f"Add a rule to rule set {code}"},
                {"label": f"Deploy v{existing_draft.get('version_number')}", "actionType": "submit",
                 "payload": f"Deploy the draft version of rule set {code}"},
            ],
        }

    res = await ctx.client.post(_rules(ctx, f"/sets/{rs['id']}/versions"))
    res.raise_for_status()
    version = res.json()
    return {
        "success": True,
        "message": (
            f"Opened DRAFT **v{version.get('version_number')}** of `{code}`, copying the active rules. "
            "Changes now go into this draft; nothing is live until you deploy it."
        ),
        "version": version,
        "last_action": _action("create_rule_version", "rule_set", str(rs["id"]),
                               "admin/rule-engine", f"Draft v{version.get('version_number')} opened on {code}"),
        "quick_actions": [
            {"label": "Add a rule", "actionType": "submit", "payload": f"Add a rule to rule set {code}"},
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


# The model writes conditions in the compact seed shape
# ({"field","operator","value"}); the API wants RuleCriteriaCreate. Translate.
# rule_evaluator.py only recognizes eq/neq/gt/gte/lt/lte/between/in_set/contains
# as stored operator values (services/tenant-service/rule_evaluator.py:170-209).
# The model (and the older seed data) writes looser synonyms — map them onto
# the canonical name so a rule the picker builds with "in one of" actually
# matches at evaluation time instead of silently never firing.
_OPERATOR_ALIASES = {
    "in": "in_set", "not_in": "in_set", "is_one_of": "in_set", "is_not_one_of": "in_set",
    "ne": "neq", "!=": "neq", "not_equals": "neq", "not_equal": "neq",
    ">": "gt", ">=": "gte", "<": "lt", "<=": "lte", "=": "eq", "==": "eq",
}


def _to_criteria(conditions: list) -> list[dict]:
    out = []
    for c in conditions or []:
        if not isinstance(c, dict):
            continue
        op = (c.get("operator") or "eq").lower()
        op = _OPERATOR_ALIASES.get(op, op)
        value = c.get("value")
        crit: dict[str, Any] = {
            "group_id": int(c.get("group_id") or 1),
            "field_name": c.get("field") or c.get("field_name") or "",
            "operator": op,
        }
        if op == "between" and isinstance(value, (list, tuple)) and len(value) == 2:
            crit["value_range_min"] = _as_float(value[0])
            crit["value_range_max"] = _as_float(value[1])
        elif op == "in_set" and isinstance(value, (list, tuple)):
            crit["value_list"] = list(value)
        elif isinstance(value, bool):
            crit["value_string"] = "true" if value else "false"
        elif isinstance(value, (int, float)):
            crit["value_numeric"] = float(value)
        elif value is not None:
            crit["value_string"] = str(value)
        out.append(crit)
    return out


_OUTCOME_TO_IMPACT_TYPE = {
    "REQUIRE_MEDICAL_EXAM": "REQUIRE_MEDICAL",
    "WAIVE_MEDICAL": "AUTO_APPROVE",
    "APPLY_COMMISSION_RATE": "APPLY_LOADING",
    "APPLY_LOADING": "APPLY_LOADING",
    "DECLINE": "DECLINE",
    "REFER": "REFER_TO_UNDERWRITER",
    "REFER_TO_UNDERWRITER": "REFER_TO_UNDERWRITER",
    "EXCLUSION": "EXCLUSION_CLAUSE",
    "HLV_MULTIPLE_LOOKUP": "FINANCIAL_JUSTIFICATION",
}


async def _draft_for(ctx: Ctx, code: str) -> tuple[dict, dict, str]:
    """Resolve (rule_set, draft_version, code) or automatically open a draft if none exists."""
    rs, detail = await _rule_set_detail(ctx, code)
    real_code = detail.get("rule_code") or detail.get("code")
    draft = _version_with_status(detail, "DRAFT")
    if not draft:
        res = await ctx.client.post(_rules(ctx, f"/sets/{rs['id']}/versions"))
        res.raise_for_status()
        draft = res.json()
    return rs, draft, real_code


@handles("add_rule_to_version")
async def _add_rule_to_version(args: dict, ctx: Ctx) -> dict:
    _rs, draft, code = await _draft_for(ctx, args.get("rule_set_code", ""))
    conditions = _parse_json_arg(args.get("conditions_json"), "conditions_json") or []
    outcome = _parse_json_arg(args.get("outcome_json"), "outcome_json") or {}
    action = args.get("action_outcome") or "REFER_TO_UNDERWRITER"

    body = {
        "name": args.get("name"),
        "rule_code": args.get("rule_code"),
        "priority": int(args.get("priority") or 100),
        "is_active": True,
        "impact_type": _OUTCOME_TO_IMPACT_TYPE.get(action.upper(), "REFER_TO_UNDERWRITER"),
        "action_outcome": action,
        "criteria": _to_criteria(conditions if isinstance(conditions, list) else [conditions]),
    }
    if isinstance(outcome, dict) and outcome:
        body["impact_data"] = {k: v for k, v in outcome.items() if k != "reason"}

    res = await ctx.client.post(_rules(ctx, f"/versions/{draft['id']}/rules"), json=body)
    res.raise_for_status()
    rule = res.json()

    return {
        "success": True,
        "message": (
            f"Added `{args.get('rule_code')}` — {args.get('name')} — to DRAFT "
            f"v{draft.get('version_number')} of `{code}` at priority {body['priority']}. "
            "Still a draft: deploy it to make it live."
        ),
        "rule": rule,
        "last_action": _action("add_rule_to_version", "rule_set", str(_rs["id"]),
                               "admin/rule-engine", f"Rule {args.get('rule_code')} added to {code}"),
        "quick_actions": [
            {"label": "Simulate it", "actionType": "submit",
             "payload": f"Simulate rule set {code} for a 45 year old with 5000000 sum assured"},
            {"label": f"Deploy v{draft.get('version_number')}", "actionType": "submit",
             "payload": f"Deploy the draft version of rule set {code}"},
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


def _find_rule(draft: dict, rule_code: str) -> dict:
    needle = (rule_code or "").strip().lower()
    rules = draft.get("rules") or []
    rule = next((r for r in rules if (r.get("rule_code") or "").lower() == needle), None)
    if not rule:
        if not rules:
            raise LookupError(f'No rule "{rule_code}" — the draft has no rules yet.')
        raise ChoiceNeeded(
            f'No rule "{rule_code}" in the draft. Which one did you mean?',
            quick_actions=[
                {"label": f"{r.get('rule_code')} — {r.get('name') or ''}".rstrip(" —"), "actionType": "submit",
                 "payload": r.get("rule_code")}
                for r in rules[:8]
            ],
        )
    return rule


@handles("update_rule")
async def _update_rule(args: dict, ctx: Ctx) -> dict:
    _rs, draft, code = await _draft_for(ctx, args.get("rule_set_code", ""))
    rule = _find_rule(draft, args.get("rule_code", ""))

    body: dict[str, Any] = {}
    if args.get("name"):
        body["name"] = args["name"]
    if args.get("priority") is not None:
        body["priority"] = int(args["priority"])
    if args.get("is_active") is not None:
        body["is_active"] = bool(args["is_active"])
    if args.get("action_outcome"):
        body["action_outcome"] = args["action_outcome"]
        body["impact_type"] = _OUTCOME_TO_IMPACT_TYPE.get(args["action_outcome"].upper(), "REFER_TO_UNDERWRITER")
    conditions = _parse_json_arg(args.get("conditions_json"), "conditions_json")
    if conditions is not None:
        body["criteria"] = _to_criteria(conditions if isinstance(conditions, list) else [conditions])
    outcome = _parse_json_arg(args.get("outcome_json"), "outcome_json")
    if isinstance(outcome, dict) and outcome:
        body["impact_data"] = {k: v for k, v in outcome.items() if k != "reason"}

    if not body:
        return {"success": False, "error": "Nothing to change — tell me which field to update."}

    res = await ctx.client.put(_rules(ctx, f"/versions/{draft['id']}/rules/{rule['id']}"), json=body)
    res.raise_for_status()
    return {
        "success": True,
        "message": f"Updated `{rule.get('rule_code')}` in DRAFT v{draft.get('version_number')} of `{code}`.",
        "rule": res.json(),
        "last_action": _action("update_rule", "rule_set", str(_rs["id"]),
                               "admin/rule-engine", f"Rule {rule.get('rule_code')} updated"),
        "quick_actions": [
            {"label": f"Deploy v{draft.get('version_number')}", "actionType": "submit",
             "payload": f"Deploy the draft version of rule set {code}"},
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


@handles("delete_rule")
async def _delete_rule(args: dict, ctx: Ctx) -> dict:
    _rs, draft, code = await _draft_for(ctx, args.get("rule_set_code", ""))
    rule = _find_rule(draft, args.get("rule_code", ""))
    res = await ctx.client.delete(_rules(ctx, f"/rules/{rule['id']}"))
    res.raise_for_status()
    return {
        "success": True,
        "message": f"Deleted `{rule.get('rule_code')}` from DRAFT v{draft.get('version_number')} of `{code}`.",
        "last_action": _action("delete_rule", "rule_set", str(_rs["id"]),
                               "admin/rule-engine", f"Rule {rule.get('rule_code')} deleted"),
        "quick_actions": [
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


@handles("deploy_rule_version")
async def _deploy_rule_version(args: dict, ctx: Ctx) -> dict:
    rs, detail = await _rule_set_detail(ctx, args.get("rule_set_code", ""))
    code = detail.get("rule_code") or detail.get("code")
    draft = _version_with_status(detail, "DRAFT")
    if not draft:
        return {
            "success": False,
            "message": f"`{code}` has no DRAFT version to deploy. Open one, make the change, then deploy.",
            "quick_actions": [
                {"label": "Open a draft version", "actionType": "submit",
                 "payload": f"Create a new draft version of rule set {code}"},
            ],
        }

    previous = _version_with_status(detail, "ACTIVE")
    res = await ctx.client.patch(
        _rules(ctx, f"/versions/{draft['id']}/status"),
        json={"status": "ACTIVE", "approved_by": ctx.exec_ctx.role or "AI Copilot"},
    )
    res.raise_for_status()

    was = f" replacing v{previous.get('version_number')}" if previous else ""
    return {
        "success": True,
        "message": (
            f"Deployed **v{draft.get('version_number')}** of `{code}`{was}. "
            f"{len(draft.get('rules') or [])} rule(s) are now live and will apply to every case "
            "evaluated from now on."
        ),
        "version": res.json(),
        "last_action": _action("deploy_rule_version", "rule_set", str(rs["id"]),
                               "admin/rule-engine", f"{code} v{draft.get('version_number')} deployed"),
        "quick_actions": [
            {"label": "Simulate the live rules", "actionType": "submit",
             "payload": f"Simulate rule set {code} for a 45 year old with 5000000 sum assured"},
            {"label": "View audit log", "actionType": "submit", "payload": "Show the rule evaluation logs"},
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


@handles("archive_rule_version")
async def _archive_rule_version(args: dict, ctx: Ctx) -> dict:
    rs, detail = await _rule_set_detail(ctx, args.get("rule_set_code", ""))
    code = detail.get("rule_code") or detail.get("code")
    active = _version_with_status(detail, "ACTIVE")
    if not active:
        return {"success": False, "message": f"`{code}` has no ACTIVE version to archive."}

    res = await ctx.client.patch(
        _rules(ctx, f"/versions/{active['id']}/status"),
        json={"status": "ARCHIVED", "approved_by": ctx.exec_ctx.role or "AI Copilot"},
    )
    res.raise_for_status()
    return {
        "success": True,
        "message": f"Archived v{active.get('version_number')} of `{code}`. It no longer applies to new evaluations.",
        "last_action": _action("archive_rule_version", "rule_set", str(rs["id"]),
                               "admin/rule-engine", f"{code} v{active.get('version_number')} archived"),
        "quick_actions": [
            {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════
# Commission engine
#
# Earnings reads use the tenant-service system of record. Prototype financial
# mutations are disabled until their backend milestones are implemented.

def _commission_client_call(name: str, args: dict) -> dict:
    return {"success": False, "message": f"{name} is not enabled in the persistent commission engine yet. No financial record was changed.",
            "quick_actions": [{"label": "Open commission earnings", "actionType": "navigate", "payload": "commissions"}]}




async def _commission_filters(args: dict, ctx: Ctx) -> dict:
    params = {}
    if args.get("payee_name"):
        res = await ctx.client.get(ctx.tsvc("/commissions/payees"))
        res.raise_for_status()
        needle = args["payee_name"].strip().casefold()
        rows = res.json()
        matches = [p for p in rows if needle in (p["name"].casefold(), p["code"].casefold())]
        if not matches:
            matches = [p for p in rows if needle in p["name"].casefold()]
        if len(matches) != 1:
            raise ValueError("Specify one exact registered producer name or code")
        params["source_id"] = matches[0]["id"]
    if args.get("period"):
        import calendar
        from datetime import datetime
        start = datetime.strptime(args["period"], "%Y-%m")
        params.update(date_from=start.strftime("%Y-%m-01"), date_to=f"{start.year:04d}-{start.month:02d}-{calendar.monthrange(start.year, start.month)[1]}")
    return params


@handles("list_commission_payees")
async def _list_commission_payees(args: dict, ctx: Ctx) -> dict:
    res = await ctx.client.get(f"{TENANT_SERVICE_URL}/tenants/{ctx.tenant_id}/commissions/payees")
    res.raise_for_status()
    rows = res.json()
    if args.get("search"):
        needle = args["search"].casefold()
        rows = [p for p in rows if needle in p["name"].casefold() or needle in p["code"].casefold()]
    if args.get("channel"):
        channel = {"DIRECT_AGENCY": "AGENT", "DIGITAL_DIRECT": "DIGITAL"}.get(args["channel"], args["channel"])
        rows = [p for p in rows if p["channel"] == channel]
    return {"success": True, "payees": rows, "message": "Registered acquisition-source payees from the commission backend."}




@handles("get_commission_ledger")
async def _get_commission_ledger(args: dict, ctx: Ctx) -> dict:
    params = await _commission_filters(args, ctx)
    if args.get('status'):
        if args['status'] not in {'ACCRUED','DRAFT','SUBMITTED','APPROVED','PAID'}:
            return {'success': False, 'message': 'Choose ACCRUED, DRAFT, SUBMITTED, APPROVED or PAID. Tax and clawback states are not automated.'}
        params['disbursement_status'] = args['status']
    params["limit"] = min(100, max(1, int(args.get("limit") or 20)))
    res = await ctx.client.get(ctx.tsvc("/commissions/earnings"), params=params)
    res.raise_for_status()
    data = res.json()
    lines = [f"{e.get('snapshot', {}).get('payee_name', 'Producer')} · {e.get('snapshot', {}).get('receipt_no', e.get('receipt_id'))}: PKR {e.get('gross_amount')} · {e.get('disbursement_status', 'ACCRUED')}" for e in data.get('items', [])]
    return {"success": True, **data, "message": 'Persisted gross commission entries:\n' + ('\n'.join(lines) or 'No matching entries.') + '\nPAID means external payment confirmation was recorded. No tax or bank transfer is implied.',
            "quick_actions": [{"label": "Open earnings", "actionType": "navigate", "payload": "commissions"}]}


@handles("get_agent_statement")
async def _get_agent_statement(args: dict, ctx: Ctx) -> dict:
    params = await _commission_filters(args, ctx)
    if not args.get("period"):
        from datetime import datetime
        params = await _commission_filters({**args, "period": datetime.utcnow().strftime("%Y-%m")}, ctx)
    res = await ctx.client.get(ctx.tsvc("/commissions/summary"), params=params)
    res.raise_for_status()
    return {"success": True, **res.json(), "period": params,
            "message": "Gross commission statement by posting date, including externally confirmed paid gross. Tax deductions and bank transfers are not automated."}


@handles("get_commission_summary")
async def _get_commission_summary(args: dict, ctx: Ctx) -> dict:
    res = await ctx.client.get(f"{TENANT_SERVICE_URL}/tenants/{ctx.tenant_id}/commissions/summary")
    res.raise_for_status()
    data = res.json()
    return {"success": True, **data, "message": f"Persisted accrued gross: PKR {data.get('accrued_gross', '0')}; externally confirmed paid gross: PKR {data.get('paid_gross', '0')}. Disbursements require separate approval and payment confirmation in Commission earnings; no bank transfer is performed."}


@handles("list_incentive_schemes")
async def _list_incentive_schemes(args: dict, ctx: Ctx) -> dict:
    return _commission_client_call("list_incentive_schemes", args)


@handles("create_incentive_scheme")
async def _create_incentive_scheme(args: dict, ctx: Ctx) -> dict:
    return _commission_client_call("create_incentive_scheme", args)


@handles("update_incentive_scheme")
async def _update_incentive_scheme(args: dict, ctx: Ctx) -> dict:
    return _commission_client_call("update_incentive_scheme", args)


@handles("delete_incentive_scheme")
async def _delete_incentive_scheme(args: dict, ctx: Ctx) -> dict:
    return _commission_client_call("delete_incentive_scheme", args)


@handles("toggle_incentive_scheme_active")
async def _toggle_incentive_scheme_active(args: dict, ctx: Ctx) -> dict:
    return _commission_client_call("toggle_incentive_scheme_active", args)



# ═══════════════════════════════════════════════════════════════════════════
# Rules catalogue authoring — Category / SubCategory / EligibilityProfile
#
# Backed by tenant-service/routers/rules.py's hierarchy endpoints. These exist
# so the agent never has to answer "you must create a category first" with a
# dead end: when a prerequisite level is missing it offers to create it, and
# these are what that offer executes.
# ═══════════════════════════════════════════════════════════════════════════

async def _categories(ctx: Ctx) -> list[dict]:
    res = await ctx.client.get(_rules(ctx, "/categories"))
    res.raise_for_status()
    return res.json()


def _find_category(cats: list[dict], code: str) -> Optional[dict]:
    needle = (code or "").strip().upper()
    if not needle:
        return None
    return next((c for c in cats if (c.get("code") or "").upper() == needle), None) or next(
        (c for c in cats if needle in (c.get("name") or "").upper()), None
    )


def _find_subcategory(category: dict, code: str) -> Optional[dict]:
    needle = (code or "").strip().upper()
    if not needle:
        return None
    subs = category.get("subcategories") or []
    return next((s for s in subs if (s.get("code") or "").upper() == needle), None) or next(
        (s for s in subs if needle in (s.get("name") or "").upper()), None
    )


def _slug_code(text: str) -> str:
    """"Claims Governance" -> "CLAIMS_GOVERNANCE". The catalogue codes are
    UPPER_SNAKE by convention; the model reliably writes prose instead."""
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in (text or ""))
    return "_".join(part.upper() for part in cleaned.split())[:60] or "CATEGORY"


@handles("create_rule_category")
async def _create_rule_category(args: dict, ctx: Ctx) -> dict:
    cats = await _categories(ctx)
    code = (args.get("code") or _slug_code(args.get("name", ""))).strip().upper()
    existing = _find_category(cats, code)
    if existing:
        return {
            "success": True,
            "message": f"Category **{existing.get('name')}** (`{existing.get('code')}`) already exists — using it.",
            "category": existing,
            "quick_actions": _catalogue_actions(existing.get("code", code)),
        }

    display_name = args.get("name") or code.replace("_", " ").title()
    res = await ctx.client.post(
        _rules(ctx, "/categories"),
        json={"code": code, "name": display_name, "description": args.get("description") or ""},
    )
    res.raise_for_status()
    # The API's create response is a bare {id, code} — the name it was given
    # never round-trips, so carry the one we sent rather than reading it back.
    created = {**res.json(), "name": display_name}
    return {
        "success": True,
        "message": (
            f"Created category **{created.get('name')}** (`{created.get('code')}`). "
            "It needs at least one subcategory before rule sets can be filed under it."
        ),
        "category": created,
        "last_action": _action("create_rule_category", "rule_category", str(created.get("id", "")),
                               "admin/rule-engine", f"Category {created.get('code')} created"),
        "quick_actions": _catalogue_actions(created.get("code", code)),
    }


def _catalogue_actions(category_code: str) -> list[dict]:
    return [
        {"label": "Add a subcategory", "actionType": "submit",
         "payload": f"Add a subcategory under category {category_code}"},
        {"label": "Create a rule set here", "actionType": "submit",
         "payload": f"Create a rule set under category {category_code}"},
        {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
    ]


@handles("create_rule_subcategory")
async def _create_rule_subcategory(args: dict, ctx: Ctx) -> dict:
    cats = await _categories(ctx)
    category = _find_category(cats, args.get("category_code", ""))
    if not category:
        known = ", ".join(c.get("code", "") for c in cats) or "none yet"
        return {
            "success": False,
            "error": f'No category "{args.get("category_code")}". Existing categories: {known}.',
            "quick_actions": [
                {"label": "Create the category first", "actionType": "submit",
                 "payload": f"Create a rule category called {args.get('category_code')}"},
            ],
        }

    code = (args.get("code") or _slug_code(args.get("name", ""))).strip().upper()
    existing = _find_subcategory(category, code)
    if existing:
        return {
            "success": True,
            "message": f"Subcategory **{existing.get('name')}** (`{existing.get('code')}`) already exists under `{category.get('code')}`.",
            "subcategory": existing,
            "quick_actions": _subcategory_actions(category.get("code", ""), existing.get("code", code)),
        }

    display_name = args.get("name") or code.replace("_", " ").title()
    res = await ctx.client.post(
        _rules(ctx, f"/categories/{category['id']}/subcategories"),
        json={"code": code, "name": display_name},
    )
    res.raise_for_status()
    # Same bare {id, code} response shape as create_category — carry the name.
    created = {**res.json(), "name": display_name}
    return {
        "success": True,
        "message": (
            f"Created subcategory **{created.get('name')}** (`{created.get('code')}`) "
            f"under **{category.get('name')}**. Rule sets can now be filed here."
        ),
        "subcategory": created,
        "last_action": _action("create_rule_subcategory", "rule_subcategory", str(created.get("id", "")),
                               "admin/rule-engine", f"Subcategory {created.get('code')} created"),
        "quick_actions": _subcategory_actions(category.get("code", ""), created.get("code", code)),
    }


def _subcategory_actions(category_code: str, subcategory_code: str) -> list[dict]:
    return [
        {"label": "Create a rule set here", "actionType": "submit",
         "payload": f"Create a rule set under {category_code} / {subcategory_code}"},
        {"label": "Add a channel profile", "actionType": "submit",
         "payload": f"Add an eligibility profile to {category_code} / {subcategory_code}"},
        {"label": "Open Rule Engine", "actionType": "navigate", "payload": "admin/rule-engine"},
    ]


@handles("create_eligibility_profile")
async def _create_eligibility_profile(args: dict, ctx: Ctx) -> dict:
    cats = await _categories(ctx)
    category = _find_category(cats, args.get("category_code", ""))
    if not category:
        known = ", ".join(c.get("code", "") for c in cats) or "none yet"
        return {"success": False, "error": f'No category "{args.get("category_code")}". Existing: {known}.'}
    sub = _find_subcategory(category, args.get("subcategory_code", ""))
    if not sub:
        known = ", ".join(s.get("code", "") for s in (category.get("subcategories") or [])) or "none yet"
        return {"success": False, "error": f'No subcategory "{args.get("subcategory_code")}" under {category.get("code")}. Existing: {known}.'}

    channel = (args.get("channel_code") or "").strip().upper()
    already = next(
        (p for p in (sub.get("eligibility_profiles") or []) if (p.get("channel_code") or "").upper() == channel),
        None,
    )
    if already:
        return {
            "success": True,
            "message": f"`{channel}` is already a channel on **{sub.get('name')}**.",
            "eligibility_profile": already,
            "quick_actions": _subcategory_actions(category.get("code", ""), sub.get("code", "")),
        }

    res = await ctx.client.post(
        _rules(ctx, f"/subcategories/{sub['id']}/eligibility-profiles"),
        json={
            "channel_code": channel,
            "min_entry_age": int(args.get("min_entry_age") or 18),
            "max_entry_age": int(args.get("max_entry_age") or 65),
            "max_maturity_age": int(args.get("max_maturity_age") or 75),
            "min_sum_assured": float(args.get("min_sum_assured") or 500000.0),
        },
    )
    res.raise_for_status()
    created = res.json()
    return {
        "success": True,
        "message": (
            f"Added channel **{channel}** to **{sub.get('name')}** — entry age "
            f"{args.get('min_entry_age') or 18}–{args.get('max_entry_age') or 65}, "
            f"maturity by {args.get('max_maturity_age') or 75}, "
            f"minimum sum assured PKR {float(args.get('min_sum_assured') or 500000):,.0f}."
        ),
        "eligibility_profile": created,
        "last_action": _action("create_eligibility_profile", "rule_subcategory", str(sub.get("id", "")),
                               "admin/rule-engine", f"Channel {channel} added to {sub.get('code')}"),
        "quick_actions": _subcategory_actions(category.get("code", ""), sub.get("code", "")),
    }


# ═══════════════════════════════════════════════════════════════════════════
# Claims — FNOL, triage, document audit, adjudication, disbursement, recovery
#
# Backed by tenant-service/routers/claims.py. Two things shape every handler
# here:
#
#   1. Claims are addressed by CLAIM NUMBER (CLM-2026-0001) or claimant name.
#      The UUID never leaves this module.
#   2. The API enforces four hard gates — a legal-transition state machine, a
#      "at least one document" gate on approve/settle, a payout-record gate on
#      Settled, and a ClaimsManager gate over PKR 500k. A raw 400 from any of
#      those is a dead end for a chat user, so `_claim_actions` reads the claim
#      and hands back the buttons that clear the *specific* gate blocking it.
#      That is what makes the flow clickable end-to-end instead of typed.
# ═══════════════════════════════════════════════════════════════════════════

CLAIM_TYPES = ("Hospitalization", "Surgery", "Death Claim", "Reimbursement")

# What a complete claim file looks like, per claim type. The API only requires
# ONE document, but an adjuster asking "what's missing?" means this.
CLAIM_DOCUMENTS: dict[str, tuple[str, ...]] = {
    "Hospitalization": ("Hospital Bill", "Discharge Summary", "CNIC", "Lab Test Report"),
    "Surgery": ("Hospital Bill", "Discharge Summary", "Lab Test Report", "CNIC"),
    "Death Claim": ("Death Certificate", "CNIC", "Hospital Bill"),
    "Reimbursement": ("Hospital Bill", "CNIC", "Lab Test Report"),
}
CLAIM_DOCUMENT_FALLBACK = ("Hospital Bill", "CNIC")

# Mirrors VALID_TRANSITIONS in routers/claims.py. Duplicated deliberately: the
# agent has to know what is legal *before* calling, so it can offer only the
# moves that will succeed rather than proposing one and eating a 400.
CLAIM_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "New": ("Triaged", "Under Investigation", "Pending Documents", "Re-Underwriting Required"),
    "Triaged": ("Under Investigation", "Pending Documents", "Referred to Manager",
                "Re-Underwriting Required", "Declined"),
    "Pending Documents": ("Under Investigation", "Triaged", "Re-Underwriting Required", "Declined"),
    "Under Investigation": ("Approved", "Partial Approval", "Declined", "Pending Documents",
                            "Referred to Manager", "Re-Underwriting Required"),
    "Referred to Manager": ("Approved", "Partial Approval", "Declined", "Under Investigation",
                            "Re-Underwriting Required"),
    "Re-Underwriting Required": ("Under Investigation", "Approved", "Partial Approval",
                                 "Declined", "Referred to Manager"),
    "Approved": ("Settled", "Closed"),
    "Partial Approval": ("Settled", "Closed"),
    "Declined": ("Closed",),
    "Settled": ("Closed",),
    "Closed": (),
}

CLAIM_MANAGER_THRESHOLD = 500_000.0
CLAIM_RETENTION_LIMIT = 5_000_000.0

CLAIM_REFERRAL_REASONS = (
    "Policy Issued < 2 Years Ago (Contestability Window)",
    "Undisclosed Pre-Existing Medical History (OCR Flag)",
    "Claim Amount Exceeds Adjuster Limit (> PKR 500k)",
    "Claim Amount Exceeds Net Retention (> PKR 5M)",
    "Post-Claim Coverage Restatement & Rider Exclusion",
    "Disability Care & Fitness-for-Duty Assessment",
)


def _claims(ctx: Ctx, path: str = "") -> str:
    return f"{TENANT_SERVICE_URL}/tenants/{ctx.tenant_id}/claims{path}"


def _claim_status(claim: dict) -> str:
    return str(claim.get("status") or "New")


def _claim_ref(claim: dict) -> str:
    """How the user (and the model) refers to this claim in the next message."""
    return claim.get("claim_number") or claim.get("claimant_name") or str(claim.get("id", ""))


def _claim_route(claim: dict) -> str:
    cid = str(claim.get("id") or "")
    return f"claims/{cid}" if cid else "claims"


def _claim_docs_missing(claim: dict) -> list[str]:
    expected = CLAIM_DOCUMENTS.get(claim.get("claim_type") or "", CLAIM_DOCUMENT_FALLBACK)
    on_file = {
        (a.get("document_type") or "").strip().lower()
        for a in (claim.get("artifacts") or [])
    }
    return [d for d in expected if d.lower() not in on_file]


def _claim_doc_count(claim: dict) -> int:
    arts = claim.get("artifacts")
    if arts is not None:
        return len(arts)
    return int(claim.get("artifacts_count") or 0)


def _upload_action(claim: dict, doc_type: str) -> dict:
    return {
        "label": f"Upload {doc_type}",
        "actionType": "upload",
        "payload": json.dumps({
            "document_type": doc_type,
            "claim_id": str(claim.get("id") or ""),
            "claim_number": claim.get("claim_number") or "",
        }),
    }


def _claim_actions(claim: dict, role: str | None = None) -> list[dict]:
    """The next legal moves on this claim, as one-click chips.

    Ordered by what an adjuster would actually do next, and filtered by the
    gates the API will enforce — so every chip shown is a chip that works.
    """
    ref = _claim_ref(claim)
    status = _claim_status(claim)
    docs = _claim_doc_count(claim)
    missing = _claim_docs_missing(claim)
    amount = float(claim.get("submitted_amount") or 0)
    approved = float(claim.get("approved_amount") or 0)
    actions: list[dict] = []

    def submit(label: str, payload: str) -> dict:
        return {"label": label, "actionType": "submit", "payload": payload}

    if status in ("New", "Triaged", "Pending Documents"):
        # Documents first: nothing downstream of triage can succeed without one.
        for doc in missing[:2]:
            actions.append(_upload_action(claim, doc))
        if status == "New":
            actions.append(submit("Triage this claim", f"Move claim {ref} to Triaged"))
        if docs:
            actions.append(submit("Start investigation", f"Move claim {ref} to Under Investigation"))
        else:
            actions.append(submit("Mark pending documents", f"Move claim {ref} to Pending Documents"))

    elif status == "Under Investigation":
        if docs == 0:
            for doc in missing[:2]:
                actions.append(_upload_action(claim, doc))
            actions.append(submit("Mark pending documents", f"Move claim {ref} to Pending Documents"))
        else:
            actions.append(submit(f"Approve PKR {amount:,.0f}", f"Adjudicate claim {ref} as APPROVED for {amount:.0f}"))
            actions.append(submit("Partial approval", f"Adjudicate claim {ref} as PARTIAL_APPROVAL"))
            actions.append(submit("Decline claim", f"Adjudicate claim {ref} as DECLINED"))
        if amount > CLAIM_MANAGER_THRESHOLD:
            actions.append(submit("Refer to manager", f"Adjudicate claim {ref} as REFERRED_TO_MANAGER"))
        if claim.get("is_contestable"):
            actions.append(submit("Refer to underwriting", f"Refer claim {ref} to underwriting"))

    elif status == "Referred to Manager":
        actions.append(submit("Approve as manager", f"Adjudicate claim {ref} as APPROVED for {amount:.0f}"))
        actions.append(submit("Partial approval", f"Adjudicate claim {ref} as PARTIAL_APPROVAL"))
        actions.append(submit("Decline claim", f"Adjudicate claim {ref} as DECLINED"))
        actions.append(submit("Send back to investigation", f"Move claim {ref} to Under Investigation"))

    elif status == "Re-Underwriting Required" and role == "ClaimsManager" and (claim.get("underwriting_review") or {}).get("ready"):
        actions.append(submit("Approve & continue", f"Resolve underwriting on claim {ref} as APPROVE_CONTINUE"))
        actions.append(submit("Approve with exclusion", f"Resolve underwriting on claim {ref} as APPROVE_WITH_EXCLUSION"))
        actions.append(submit("Approve with loading", f"Resolve underwriting on claim {ref} as APPROVE_WITH_LOADING"))
        actions.append(submit("Decline — non-disclosure", f"Resolve underwriting on claim {ref} as DECLINE_NON_DISCLOSURE"))

    elif status in ("Approved", "Partial Approval"):
        payable = approved or amount
        actions.append(submit(f"Disburse PKR {payable:,.0f}", f"Issue claim payout for {ref} of {payable:.0f} by Bank Transfer"))
        coverage = float(claim.get("coverage_amount") or 0)
        if coverage > CLAIM_RETENTION_LIMIT and not claim.get("reinsurance_referral_id"):
            actions.append(submit("Recover from reinsurer", f"Refer claim {ref} to reinsurance"))
        actions.append(submit("Close without payout", f"Move claim {ref} to Closed"))

    elif status == "Settled":
        actions.append(submit("Close the claim", f"Move claim {ref} to Closed"))
        actions.append(submit("Recover from reinsurer", f"Refer claim {ref} to reinsurance"))

    elif status == "Declined":
        actions.append(submit("Close the claim", f"Move claim {ref} to Closed"))
        actions.append(submit("Reopen investigation", f"Move claim {ref} to Under Investigation"))

    elif status == "Reinsurance Referred":
        actions.append(submit("View claim file", f"Show claim {ref}"))

    if status != "Closed":
        actions.append(submit("What's missing?", f"What documents are missing on claim {ref}?"))
    actions.append({"label": "Open claim file", "actionType": "navigate", "payload": _claim_route(claim)})
    return actions[:6]


def _claim_summary(claim: dict) -> str:
    status = _claim_status(claim)
    lines = [
        f"**{claim.get('claim_number')}** — {claim.get('claimant_name')} · "
        f"{claim.get('claim_type')} · **{status}**",
        f"Claimed **PKR {float(claim.get('submitted_amount') or 0):,.0f}**"
        + (f" · approved PKR {float(claim.get('approved_amount') or 0):,.0f}" if claim.get("approved_amount") else "")
        + (f" · settled PKR {float(claim.get('settlement_amount') or 0):,.0f}" if claim.get("settlement_amount") else ""),
    ]
    if claim.get("policy_number"):
        lines.append(f"Policy `{claim['policy_number']}` · {claim.get('policy_type') or '—'} · "
                     f"cover PKR {float(claim.get('coverage_amount') or 0):,.0f}")
    flags = []
    if claim.get("duplicate_flag"):
        flags.append("⚠️ duplicate suspected")
    if float(claim.get("fraud_probability") or 0) >= 0.5:
        flags.append(f"⚠️ fraud probability {float(claim['fraud_probability']):.0%}")
    if claim.get("is_contestable"):
        flags.append("⚠️ inside the 2-year contestability window")
    if float(claim.get("submitted_amount") or 0) > CLAIM_MANAGER_THRESHOLD:
        flags.append("needs ClaimsManager sign-off (> PKR 500k)")
    if flags:
        lines.append("· ".join(flags))
    docs = _claim_doc_count(claim)
    lines.append(f"Documents on file: **{docs}**" + (f" — missing {', '.join(_claim_docs_missing(claim))}" if _claim_docs_missing(claim) else " — file complete"))
    nxt = CLAIM_TRANSITIONS.get(status, ())
    if nxt:
        lines.append(f"Legal next states: {', '.join(nxt)}")
    return "\n".join(lines)


async def _list_claims_raw(ctx: Ctx, params: Optional[dict] = None) -> list[dict]:
    res = await ctx.client.get(_claims(ctx), params=params or None)
    res.raise_for_status()
    return res.json()


async def _resolve_claim(args: dict, ctx: Ctx) -> dict:
    """"Which claim did they mean?" — by number, then by claimant name.

    Returns the FULL detail payload (artifacts, history, payouts), because
    every caller needs the document count to decide what is even legal.
    """
    number = (args.get("claim_number") or "").strip()
    name = (args.get("claimant_name") or args.get("cnic") or "").strip()
    claims = await _list_claims_raw(ctx, {"search": number or name} if (number or name) else None)

    match = None
    if number:
        match = next((c for c in claims if (c.get("claim_number") or "").lower() == number.lower()), None)
        if not match:
            match = next((c for c in claims if str(c.get("id")) == number), None)
    if not match and name:
        match = next((c for c in claims if name.lower() in (c.get("claimant_name") or "").lower()), None)
        if not match:
            match = next((c for c in claims if name.lower() in (c.get("policy_number") or "").lower()), None)
    if not match and len(claims) == 1:
        match = claims[0]

    if not match:
        hint = number or name or "that"
        raise LookupError(
            f'No claim found for "{hint}". Register a First Notice of Loss first, '
            "or ask me to list the open claims."
        )

    detail = await ctx.client.get(_claims(ctx, f"/{match['id']}"))
    detail.raise_for_status()
    return detail.json()


@handles("list_claims")
async def _list_claims(args: dict, ctx: Ctx) -> dict:
    params = {}
    for key in ("status", "claim_type", "search"):
        if args.get(key):
            params[key] = args[key]
    claims = await _list_claims_raw(ctx, params)
    if not claims:
        return {
            "success": True,
            "message": "No claims match that." if params else "No claims have been registered yet.",
            "claims": [],
            "quick_actions": [
                {"label": "Register a claim (FNOL)", "actionType": "submit", "payload": "Register a new claim"},
                {"label": "Open Claims", "actionType": "navigate", "payload": "claims"},
            ],
        }

    lines = "\n".join(
        f"- `{c.get('claim_number')}` **{c.get('claimant_name')}** — {c.get('claim_type')} · "
        f"PKR {float(c.get('submitted_amount') or 0):,.0f} · **{_claim_status(c)}**"
        + (" ⚠️ duplicate" if c.get("duplicate_flag") else "")
        + (f" · {c.get('artifacts_count') or 0} doc(s)")
        for c in claims[:15]
    )
    actionable = [c for c in claims if _claim_status(c) not in ("Closed", "Settled")]
    qa: list[dict] = []
    for c in actionable[:3]:
        qa.append({"label": f"Work {c.get('claim_number')}", "actionType": "submit",
                   "payload": f"Show claim {c.get('claim_number')}"})
    qa.append({"label": "Register a claim (FNOL)", "actionType": "submit", "payload": "Register a new claim"})
    qa.append({"label": "Open Claims", "actionType": "navigate", "payload": "claims"})

    return {
        "success": True,
        "message": f"{len(claims)} claim(s){' matching that filter' if params else ''}:\n{lines}",
        "claims": claims,
        "quick_actions": qa[:6],
    }


@handles("get_claim_details")
async def _get_claim_details(args: dict, ctx: Ctx) -> dict:
    claim = await _resolve_claim(args, ctx)
    lines = [_claim_summary(claim)]

    history = claim.get("status_history") or []
    if history:
        lines.append("")
        lines.append("**Recent activity:**")
        for h in history[:4]:
            lines.append(f"- {h.get('from_status') or '—'} → **{h.get('to_status')}** by {h.get('actor_name')}"
                         + (f" · {h['notes']}" if h.get("notes") else ""))

    payouts = claim.get("payouts") or []
    if payouts:
        lines.append("")
        lines.append("**Payouts:** " + ", ".join(
            f"PKR {float(p.get('amount') or 0):,.0f} via {p.get('method')} ({p.get('reference_number')})"
            for p in payouts[:3]
        ))

    if claim.get("underwriting_referral_reason"):
        lines.append("")
        lines.append(f"**Referred to underwriting for:** {claim['underwriting_referral_reason']}")
    if claim.get("underwriting_decision_notes"):
        lines.append(f"**Underwriting note:** {claim['underwriting_decision_notes']}")

    ws = await _claim_workspace(ctx, claim)
    if ws:
        # In the claims workflow: its stage, checklist and next legal steps are the truth,
        # not the register's generic document list.
        from claim_workflow_tools import _actions as workflow_actions, _summary as workflow_summary
        lines = [lines[0].split("\nDocuments on file:")[0]] + lines[1:]
        return {
            "success": True,
            "message": "\n".join(lines) + "\n\n" + workflow_summary(ws),
            "claim": claim,
            "claim_workflow": ws,
            "quick_actions": workflow_actions(ws, str(claim["policy_id"])),
        }
    return {
        "success": True,
        "message": "\n".join(lines),
        "claim": claim,
        "navigate": {"route": _claim_route(claim), "entity_id": str(claim.get("id") or ""), "highlight": False},
        "quick_actions": _claim_actions(claim, ctx.exec_ctx.role),
    }


@handles("get_claims_dashboard")
async def _get_claims_dashboard(args: dict, ctx: Ctx) -> dict:
    claims = await _list_claims_raw(ctx)
    if not claims:
        return {
            "success": True,
            "message": "No claims registered yet — the book is clean.",
            "quick_actions": [
                {"label": "Register a claim (FNOL)", "actionType": "submit", "payload": "Register a new claim"},
                {"label": "Open Claims", "actionType": "navigate", "payload": "claims"},
            ],
        }

    by_status: dict[str, int] = {}
    submitted = settled = 0.0
    blocked_on_docs: list[dict] = []
    needs_manager: list[dict] = []
    for c in claims:
        st = _claim_status(c)
        by_status[st] = by_status.get(st, 0) + 1
        submitted += float(c.get("submitted_amount") or 0)
        settled += float(c.get("settlement_amount") or 0)
        if st not in ("Closed", "Settled", "Declined") and not (c.get("artifacts_count") or 0):
            blocked_on_docs.append(c)
        if st == "Referred to Manager" or (
            st in ("Under Investigation", "Triaged") and float(c.get("submitted_amount") or 0) > CLAIM_MANAGER_THRESHOLD
        ):
            needs_manager.append(c)

    open_count = sum(v for k, v in by_status.items() if k not in ("Closed", "Settled", "Declined"))
    lines = [
        f"**{len(claims)} claim(s)** · {open_count} still open",
        f"Submitted **PKR {submitted:,.0f}** · settled **PKR {settled:,.0f}**",
        "",
        "| Status | Count |", "| :-- | --: |",
        *(f"| {k} | {v} |" for k, v in sorted(by_status.items(), key=lambda kv: -kv[1])),
    ]
    if blocked_on_docs:
        lines.append("")
        lines.append(f"⚠️ **{len(blocked_on_docs)}** claim(s) cannot be approved — no documents on file: "
                     + ", ".join(f"`{c.get('claim_number')}`" for c in blocked_on_docs[:5]))
    if needs_manager:
        lines.append(f"⚠️ **{len(needs_manager)}** claim(s) need ClaimsManager sign-off: "
                     + ", ".join(f"`{c.get('claim_number')}`" for c in needs_manager[:5]))

    qa: list[dict] = []
    if blocked_on_docs:
        c = blocked_on_docs[0]
        qa.append({"label": f"Fix documents on {c.get('claim_number')}", "actionType": "submit",
                   "payload": f"What documents are missing on claim {c.get('claim_number')}?"})
    if needs_manager:
        c = needs_manager[0]
        qa.append({"label": f"Decide {c.get('claim_number')}", "actionType": "submit",
                   "payload": f"Show claim {c.get('claim_number')}"})
    qa += [
        {"label": "Show open claims", "actionType": "submit", "payload": "List claims that are Under Investigation"},
        {"label": "Register a claim (FNOL)", "actionType": "submit", "payload": "Register a new claim"},
        {"label": "Open Claims", "actionType": "navigate", "payload": "claims"},
    ]
    return {
        "success": True,
        "message": "\n".join(lines),
        "claims": claims,
        "quick_actions": qa[:6],
    }


async def _claim_workspace(ctx: Ctx, claim: dict) -> Optional[dict]:
    """The claim's claims-management workspace, or None when it is register-only."""
    if not claim.get("policy_id") or not claim.get("id"):
        return None
    try:
        res = await ctx.client.get(ctx.tsvc(f"/policies/{claim['policy_id']}/claims-management/{claim['id']}"))
        if res.status_code != 200:
            return None
        ws = res.json()
        return ws if isinstance(ws, dict) and ws.get("claim") else None
    except (httpx.HTTPError, ValueError):
        return None


def _workflow_document_answer(claim: dict, ws: dict) -> dict:
    """The checklist the claims workflow actually holds — category- and plan-specific — rather
    than the register's generic per-type list."""
    from claim_workflow_tools import _actions as workflow_actions, _current_stage
    items = (ws.get("documents") or {}).get("items") or []
    prog = (ws.get("documents") or {}).get("progress") or {}
    outstanding = [d for d in items if d.get("required") and d.get("status") not in ("Received", "Waived")]
    waived = [d for d in items if d.get("status") == "Waived"]
    ref = ws["claim"]["claim_number"]
    lines = [f"Document file for **{ref}** — {prog.get('received', 0)} of {prog.get('required', 0)} required in"
             + (f" ({len(waived)} waived)" if waived else "") + ":"]
    icon = {"Received": "✅", "Waived": "➖"}
    for d in items:
        lines.append(f"- {icon.get(d.get('status'), '⬜')} {d['label']}"
                     + (" _(optional)_" if not d.get("required") else "")
                     + (f" — waived: {d['note']}" if d.get("status") == "Waived" and d.get("note") else ""))
    if outstanding:
        lines.append(f"\nStill needed: {', '.join(d['label'] for d in outstanding)}.")
    else:
        stage = _current_stage(ws)
        lines.append("\n**The document file is complete** — nothing is missing."
                     + (f" Next: **{stage['title']} — {stage['label']}**." if stage else ""))
    return {"success": True, "message": "\n".join(lines), "claim": claim, "claim_workflow": ws,
            "missing": [d["label"] for d in outstanding],
            "quick_actions": workflow_actions(ws, str(claim["policy_id"]))}


@handles("get_claim_document_checklist")
async def _get_claim_document_checklist(args: dict, ctx: Ctx) -> dict:
    claim = await _resolve_claim(args, ctx)
    ws = await _claim_workspace(ctx, claim)
    if ws:
        return _workflow_document_answer(claim, ws)
    expected = CLAIM_DOCUMENTS.get(claim.get("claim_type") or "", CLAIM_DOCUMENT_FALLBACK)
    on_file = [(a.get("document_type") or "?") for a in (claim.get("artifacts") or [])]
    missing = _claim_docs_missing(claim)

    lines = [f"Document file for **{claim.get('claim_number')}** ({claim.get('claim_type')}):"]
    for doc in expected:
        lines.append(f"- {'✅' if doc not in missing else '⬜'} {doc}")
    extra = [d for d in on_file if d not in expected]
    for doc in extra:
        lines.append(f"- ✅ {doc} _(additional)_")
    if not on_file:
        lines.append("")
        lines.append("⚠️ Nothing on file yet — the platform blocks approval, payout and settlement "
                     "until at least one verified document is attached.")

    qa = [_upload_action(claim, d) for d in missing[:3]]
    if on_file:
        qa.append({"label": "Continue adjudication", "actionType": "submit",
                   "payload": f"Show claim {_claim_ref(claim)}"})
    qa.append({"label": "Open claim file", "actionType": "navigate", "payload": _claim_route(claim)})

    return {
        "success": True,
        "message": "\n".join(lines),
        "claim": claim,
        "missing": missing,
        "quick_actions": qa[:6],
    }


async def _resolve_claim_policy(args: dict, ctx: Ctx) -> dict:
    """Which policy is the FNOL against? Number first, then claimant/CNIC.

    Only policies that can actually carry a claim are candidates — you cannot
    claim on a proposal that was never issued.
    """
    res = await ctx.client.get(ctx.tsvc("/policies"))
    res.raise_for_status()
    policies = res.json()
    claimable = [p for p in policies if (p.get("status") or "").lower() in ("active", "pendingpayment", "lapsed", "matured")]
    pool = claimable or policies

    number = (args.get("policy_number") or "").strip()
    if number:
        match = next((p for p in pool if (p.get("policy_number") or "").lower() == number.lower()), None) \
            or next((p for p in pool if str(p.get("id")) == number), None)
        if match:
            return match

    name = (args.get("claimant_name") or "").strip()
    if name:
        match = next((p for p in pool if name.lower() in (p.get("customer_name") or "").lower()), None)
        if match:
            return match

    cnic = (args.get("cnic") or "").strip()
    if cnic:
        cust = await ctx.client.get(ctx.tsvc("/customers"))
        cust.raise_for_status()
        customer = _find_customer(cust.json(), cnic, None)
        if customer:
            match = next((p for p in pool if str(p.get("customer_id")) == str(customer.get("id"))), None)
            if match:
                return match

    if not pool:
        raise LookupError(
            "There are no policies to claim against yet. A claim needs an issued policy — "
            "run the underwriting journey first."
        )
    hint = number or name or cnic or "that"
    raise ChoiceNeeded(
        f'No policy matches "{hint}". Which policy is this claim against?',
        quick_actions=[
            {"label": f"{p.get('policy_number')} — {p.get('customer_name')}", "actionType": "submit",
             "payload": f"Register a claim on policy {p.get('policy_number')}"}
            for p in pool[:6]
        ],
    )


async def fetch_claimable_policies(exec_ctx: ExecCtx) -> list[dict]:
    """Policies a claim can actually be filed against, for callers outside a
    handler (graph.py's FNOL policy picker).

    A proposal that was never issued cannot carry a loss, so unissued statuses
    are filtered out here rather than offered to the user and then rejected by
    the API. Falls back to the full list only when the filter empties it — an
    empty picker is worse than a slightly permissive one.
    """
    client = await _shared_client()
    scoped = _ScopedClient(client, headers=exec_ctx.headers, timeout=30.0)
    res = await scoped.get(
        f"{TENANT_SERVICE_URL}/tenants/{exec_ctx.effective_tenant_id}/policies"
    )
    res.raise_for_status()
    policies = res.json()
    claimable = [
        p for p in policies
        if (p.get("status") or "").lower() in ("active", "pendingpayment", "lapsed", "matured")
    ]
    return claimable or policies


# Which register claim types each claims-management benefit pays for. The register
# has no separate accidental-death or disability type: an accidental death is a
# Death Claim, and disability is only claimable through the claims workflow.
_BENEFIT_CLAIM_TYPES = {
    "Death": ("Death Claim",),
    "AccidentalDeath": ("Death Claim",),
    "Hospitalization": ("Hospitalization", "Surgery", "Reimbursement"),
}


async def _covered_claim_types(policy: dict, ctx: Ctx) -> tuple[tuple[str, ...], dict[str, str], dict]:
    """The claim types this policy actually covers, read from the same benefit menu
    the policy's Claims Management page shows — plus why each other type isn't covered.
    Falls back to every type if the benefit menu can't be read, so an outage never
    blocks an FNOL (the workflow's eligibility check still applies afterwards).
    Also returns the product's own claim rules (plan maximum, exclusions, intimation days)."""
    try:
        res = await ctx.client.get(ctx.tsvc(f"/policies/{policy['id']}/claims-management"))
        res.raise_for_status()
        overview = res.json()
        benefits = overview.get("benefits") or []
        product_rules = (overview.get("rules") or {}).get("product") or {}
    except (httpx.HTTPError, ValueError, KeyError):
        return CLAIM_TYPES, {}, {}
    covered: list[str] = []
    reasons: dict[str, str] = {}
    for b in benefits:
        for t in _BENEFIT_CLAIM_TYPES.get(b.get("category"), ()):
            if b.get("available"):
                if t not in covered:
                    covered.append(t)
            else:
                reasons.setdefault(t, b.get("detail") or f"{b.get('label')} is not covered.")
    return tuple(t for t in CLAIM_TYPES if t in covered), {t: r for t, r in reasons.items() if t not in covered}, product_rules


_DEATH_CAUSES = ("Natural / illness", "Accident", "Suicide", "Other unnatural")
_WORKFLOW_CATEGORY = {"Death Claim": "Death", "Hospitalization": "Hospitalization", "Surgery": "Hospitalization",
                      "Reimbursement": "Hospitalization"}


async def _adopt_new_claim(ctx: Ctx, policy: dict, claim: dict, claim_type: str, cause: Optional[str]) -> Optional[dict]:
    category = _WORKFLOW_CATEGORY.get(claim_type)
    if not category or not claim.get("id"):
        return None
    body = {"category": category, "covered_person_relationship": "Self"}
    if cause:
        body["cause"] = cause
    try:
        res = await ctx.client.post(
            ctx.tsvc(f"/policies/{policy['id']}/claims-management/{claim['id']}/adopt"), json=body)
        res.raise_for_status()
        ws = res.json()
        return ws if isinstance(ws, dict) and ws.get("claim") else None
    except httpx.HTTPError:
        return None


def _plan_rule_warnings(product_rules: dict, policy: dict, claim_type: str, amount: float,
                        incident_date: Optional[str]) -> list[str]:
    """What the product's own wording says about this claim — said at FNOL, not discovered at payment."""
    out: list[str] = []
    plan_max = product_rules.get("max_sum_assured")
    cover = float(policy.get("coverage_amount") or 0)
    if plan_max and max(cover, amount) > float(plan_max):
        out.append(f"⚠️ **Above the plan's maximum** — {policy.get('product_name')} covers at most PKR {float(plan_max):,.0f}, "
                   f"but this {'policy' if cover > float(plan_max) else 'claim'} is for PKR {max(cover, amount):,.0f}. "
                   "Underwriting must confirm the contractual benefit before anything is paid.")
    death = claim_type == "Death Claim"
    if death and product_rules.get("pre_existing_excluded"):
        start = policy.get("effective_date") or policy.get("issue_date")
        days = None
        try:
            if start:
                days = (date.fromisoformat(str(incident_date or date.today().isoformat())[:10]) - date.fromisoformat(str(start)[:10])).days
        except ValueError:
            days = None
        early = days is not None and 0 <= days < 365
        out.append(("⚠️ **Early death claim** — death " + (f"{days} day(s) " if days is not None else "") + "after cover started. "
                    if early else "") + "This plan **excludes death from pre-existing medical conditions**: prior treatment "
                   "records are required to confirm the cause did not exist before cover began.")
    if death and product_rules.get("suicide_excluded_any_time"):
        out.append("This plan excludes **suicide at any time** — if that is the cause, no death benefit is payable.")
    days_limit = product_rules.get("intimation_days")
    if days_limit and incident_date:
        try:
            late = (date.today() - date.fromisoformat(str(incident_date)[:10])).days
            if late > int(days_limit):
                out.append(f"⚠️ Intimated {late} days after the event — the plan asks for intimation within {days_limit} days.")
        except ValueError:
            pass
    return out


@handles("register_claim")
async def _register_claim(args: dict, ctx: Ctx) -> dict:
    policy = await _resolve_claim_policy(args, ctx)
    number = policy.get("policy_number")
    covered, not_covered, product_rules = await _covered_claim_types(policy, ctx)
    if not covered:
        return {
            "success": False,
            "error": f"Policy {number} ({policy.get('product_name') or '—'}) has no claimable benefit on record, "
                     "so no claim can be registered against it.",
            "quick_actions": [{"label": "Open claims workflow", "actionType": "embed", "payload": f"post-issuance/{policy['id']}"}],
        }

    claim_type = (args.get("claim_type") or "").strip()
    matched_type = next((t for t in CLAIM_TYPES if t.lower() == claim_type.lower()), None) \
        or next((t for t in CLAIM_TYPES if claim_type and claim_type.lower() in t.lower()), None)
    chips = [
        {"label": t, "actionType": "submit",
         "payload": f"Register a {t} claim on policy {number}"
                    + (f" for {args['submitted_amount']:.0f}" if args.get("submitted_amount") else "")}
        for t in covered
    ]
    if matched_type and matched_type not in covered:
        return {
            "success": False,
            "error": f"{matched_type} is not covered on {number} ({policy.get('product_name') or '—'}). "
                     f"{not_covered.get(matched_type, '')} It covers: {', '.join(covered)}.".replace("  ", " "),
            "quick_actions": chips,
        }
    if not matched_type and len(covered) == 1:
        matched_type = covered[0]          # one covered benefit is not a question
    if not matched_type:
        return {
            "success": False,
            "error": f"What kind of claim is this on policy {number}? It covers: {', '.join(covered)}.",
            "quick_actions": chips,
        }

    # A death claim's checklist depends on the cause (illness vs accident / unnatural), so
    # ask it now rather than registering a claim the workflow can't build a checklist for.
    cause = args.get("cause")
    if matched_type == "Death Claim" and cause not in _DEATH_CAUSES:
        amount_part = f" for {float(args['submitted_amount']):.0f}" if args.get("submitted_amount") else ""
        return {
            "success": False,
            "error": f"What was the cause of death on {number}? It decides which documents are needed.",
            "quick_actions": [
                {"label": c, "actionType": "submit",
                 "payload": f"Register a Death Claim claim on policy {number}{amount_part}, cause: {c}"}
                for c in _DEATH_CAUSES
            ],
        }

    amount = _as_float(args.get("submitted_amount"))
    if not amount or amount <= 0:
        cover = float(policy.get("coverage_amount") or 0)
        suggestions = [a for a in (50_000, 200_000, 500_000, cover) if a and a <= (cover or a)]
        return {
            "success": False,
            "error": f"How much is being claimed on {policy.get('policy_number')} "
                     f"(cover PKR {cover:,.0f})?",
            "quick_actions": [
                {"label": f"PKR {a:,.0f}", "actionType": "submit",
                 "payload": f"Register a {matched_type} claim on policy {policy.get('policy_number')} for {a:.0f}"
                            + (f", cause: {cause}" if cause else "")}
                for a in dict.fromkeys(suggestions)
            ][:4],
        }

    body: dict[str, Any] = {
        "policy_id": str(policy["id"]),
        "claim_type": matched_type,
        "submitted_amount": float(amount),
    }
    if args.get("incident_date"):
        body["incident_date"] = args["incident_date"]
    if args.get("notes"):
        body["notes"] = args["notes"]

    res = await ctx.client.post(_claims(ctx), json=body)
    res.raise_for_status()
    claim = res.json()

    # Put the claim straight into the claims workflow: eligibility on the event date, the
    # product's own exclusions and the document checklist run now — never a separate
    # "adopt" step for the user. If that fails the claim stays registered and can be adopted.
    workspace = await _adopt_new_claim(ctx, policy, claim, matched_type, cause)

    warn = _plan_rule_warnings(product_rules, policy, matched_type, float(amount), body.get("incident_date"))
    if claim.get("duplicate_flag"):
        warn.append("⚠️ **Duplicate suspected** — a claim of the same type and amount already exists on this policy. "
                    "Approving it will require written rationale (15+ characters).")
    if claim.get("is_contestable"):
        warn.append("⚠️ The policy is inside its **2-year contestability window** — a re-underwriting referral may be required.")
    if float(amount) > CLAIM_MANAGER_THRESHOLD:
        warn.append(f"⚠️ Over PKR {CLAIM_MANAGER_THRESHOLD:,.0f} — approval needs a **ClaimsManager**.")

    message = (
        f"Registered FNOL **{claim.get('claim_number')}** — {matched_type} for "
        f"PKR {float(amount):,.0f} on policy `{policy.get('policy_number')}` "
        f"({policy.get('customer_name')}). AI recommendation: **{claim.get('ai_recommendation')}**. "
        f"Linked SLA case opened."
    )
    if warn:
        message += "\n\n" + "\n".join(warn)
    if workspace:
        from claim_workflow_tools import _actions as workflow_actions, _summary as workflow_summary
        message += "\n\n" + workflow_summary(workspace)
        return {
            "success": True,
            "message": message,
            "claim": claim,
            "claim_workflow": workspace,
            "last_action": _action("register_claim", "claim", str(claim.get("id", "")),
                                   f"post-issuance/{policy['id']}", f"Claim {claim.get('claim_number')} registered"),
            "quick_actions": workflow_actions(workspace, str(policy["id"])),
        }
    message += "\n\nNothing can be approved or settled until at least one document is on file."

    return {
        "success": True,
        "message": message,
        "claim": claim,
        "last_action": _action("register_claim", "claim", str(claim.get("id", "")),
                               _claim_route(claim), f"Claim {claim.get('claim_number')} registered"),
        "navigate": {"route": _claim_route(claim), "entity_id": str(claim.get("id") or ""), "highlight": False},
        "quick_actions": _claim_actions(claim, ctx.exec_ctx.role),
    }


@handles("update_claim_status")
async def _update_claim_status(args: dict, ctx: Ctx) -> dict:
    claim = await _resolve_claim(args, ctx)
    current = _claim_status(claim)
    target = (args.get("new_status") or "").strip()
    legal = CLAIM_TRANSITIONS.get(current, ())

    resolved = next((s for s in legal if s.lower() == target.lower()), None) \
        or next((s for s in legal if target and target.lower() in s.lower()), None)
    if not resolved:
        return {
            "success": False,
            "error": (
                f"`{claim.get('claim_number')}` is **{current}** — it cannot move to \"{target}\". "
                + (f"Legal next states: {', '.join(legal)}." if legal else "It is closed; nothing further is possible.")
            ),
            "quick_actions": [
                {"label": s, "actionType": "submit", "payload": f"Move claim {_claim_ref(claim)} to {s}"}
                for s in legal[:4]
            ] + [{"label": "Open claim file", "actionType": "navigate", "payload": _claim_route(claim)}],
        }

    # Pre-flight the two gates the API enforces, so the user gets buttons that
    # clear the blocker rather than a 400 they cannot act on.
    if resolved in ("Approved", "Partial Approval", "Settled") and _claim_doc_count(claim) == 0:
        missing = _claim_docs_missing(claim)
        return {
            "success": False,
            "error": (
                f"Cannot move `{claim.get('claim_number')}` to **{resolved}** — no documents are on file. "
                f"At least one verified claim document is required."
            ),
            "quick_actions": [_upload_action(claim, d) for d in missing[:3]]
                             + [{"label": "Open claim file", "actionType": "navigate", "payload": _claim_route(claim)}],
        }
    if resolved == "Settled" and not (claim.get("payouts") or []):
        payable = float(claim.get("approved_amount") or claim.get("submitted_amount") or 0)
        return {
            "success": False,
            "error": (
                f"`{claim.get('claim_number')}` cannot be marked **Settled** without a disbursement record. "
                "Issue the payout instead — that settles it in one step."
            ),
            "quick_actions": [
                {"label": f"Disburse PKR {payable:,.0f}", "actionType": "submit",
                 "payload": f"Issue claim payout for {_claim_ref(claim)} of {payable:.0f} by Bank Transfer"},
                {"label": "Open claim file", "actionType": "navigate", "payload": _claim_route(claim)},
            ],
        }

    body = {"status": resolved}
    if args.get("notes"):
        body["notes"] = args["notes"]
    res = await ctx.client.patch(_claims(ctx, f"/{claim['id']}/status"), json=body)
    res.raise_for_status()
    updated = {**claim, **res.json()}

    return {
        "success": True,
        "message": f"`{claim.get('claim_number')}` moved **{current} → {resolved}**.\n\n" + _claim_summary(updated),
        "claim": updated,
        "last_action": _action("update_claim_status", "claim", str(claim.get("id", "")),
                               _claim_route(claim), f"{claim.get('claim_number')} → {resolved}"),
        "quick_actions": _claim_actions(updated, ctx.exec_ctx.role),
    }


@handles("adjudicate_claim")
async def _adjudicate_claim(args: dict, ctx: Ctx) -> dict:
    claim = await _resolve_claim(args, ctx)
    decision = (args.get("decision") or "").strip().upper()
    if decision not in ("APPROVED", "PARTIAL_APPROVAL", "DECLINED", "REFERRED_TO_MANAGER"):
        return {
            "success": False,
            "error": f"What is the decision on `{claim.get('claim_number')}`?",
            "quick_actions": _claim_actions(claim, ctx.exec_ctx.role),
        }

    submitted = float(claim.get("submitted_amount") or 0)

    if decision in ("APPROVED", "PARTIAL_APPROVAL") and _claim_doc_count(claim) == 0:
        missing = _claim_docs_missing(claim)
        return {
            "success": False,
            "error": (
                f"`{claim.get('claim_number')}` has no documents on file — approval is blocked until "
                "at least one verified document is attached."
            ),
            "quick_actions": [_upload_action(claim, d) for d in missing[:3]]
                             + [{"label": "Decline instead", "actionType": "submit",
                                 "payload": f"Adjudicate claim {_claim_ref(claim)} as DECLINED"}],
        }

    notes = args.get("notes")
    if claim.get("duplicate_flag") and decision in ("APPROVED", "PARTIAL_APPROVAL") and len((notes or "").strip()) < 15:
        return {
            "success": False,
            "error": (
                f"`{claim.get('claim_number')}` is flagged as a **possible duplicate**. Approving it needs a written "
                "adjudicator rationale of at least 15 characters. Pick one, or dictate your own:"
            ),
            "quick_actions": [
                {"label": "Different incident date", "actionType": "submit",
                 "payload": f"Adjudicate claim {_claim_ref(claim)} as {decision} with notes "
                            "'Verified against prior claim: distinct incident date and separate admission — not a duplicate.'"},
                {"label": "Separate treatment episode", "actionType": "submit",
                 "payload": f"Adjudicate claim {_claim_ref(claim)} as {decision} with notes "
                            "'Documents confirm a separate treatment episode with independent hospital billing.'"},
                {"label": "Prior claim was reversed", "actionType": "submit",
                 "payload": f"Adjudicate claim {_claim_ref(claim)} as {decision} with notes "
                            "'Earlier matching claim was reversed and never disbursed; this is the valid submission.'"},
                {"label": "Decline as duplicate", "actionType": "submit",
                 "payload": f"Adjudicate claim {_claim_ref(claim)} as DECLINED"},
            ],
        }

    approved = _as_float(args.get("approved_amount"))
    if decision == "APPROVED" and not approved:
        approved = submitted
    if decision == "PARTIAL_APPROVAL" and not approved:
        return {
            "success": False,
            "error": f"How much of the PKR {submitted:,.0f} claimed on `{claim.get('claim_number')}` is being approved?",
            "quick_actions": [
                {"label": f"{pct}% — PKR {submitted * pct / 100:,.0f}", "actionType": "submit",
                 "payload": f"Adjudicate claim {_claim_ref(claim)} as PARTIAL_APPROVAL for {submitted * pct / 100:.0f}"}
                for pct in (75, 50, 25)
            ] + [{"label": "Approve in full", "actionType": "submit",
                  "payload": f"Adjudicate claim {_claim_ref(claim)} as APPROVED for {submitted:.0f}"}],
        }
    if approved and approved > submitted:
        return {
            "success": False,
            "error": f"PKR {approved:,.0f} exceeds the PKR {submitted:,.0f} claimed — the approved amount cannot be higher.",
            "quick_actions": [
                {"label": f"Approve the full PKR {submitted:,.0f}", "actionType": "submit",
                 "payload": f"Adjudicate claim {_claim_ref(claim)} as APPROVED for {submitted:.0f}"},
            ],
        }

    body: dict[str, Any] = {"decision": decision}
    if approved:
        body["approved_amount"] = float(approved)
    if notes:
        body["notes"] = notes
    res = await ctx.client.post(_claims(ctx, f"/{claim['id']}/adjudicate"), json=body)
    res.raise_for_status()
    updated = {**claim, **res.json()}

    verdict = {
        "APPROVED": f"**Approved** for PKR {float(updated.get('approved_amount') or 0):,.0f}",
        "PARTIAL_APPROVAL": f"**Partially approved** — PKR {float(updated.get('approved_amount') or 0):,.0f} of PKR {submitted:,.0f}",
        "DECLINED": "**Declined**",
        "REFERRED_TO_MANAGER": "**Referred to the claims manager**",
    }[decision]

    return {
        "success": True,
        "message": f"`{claim.get('claim_number')}` — {verdict}.\n\n" + _claim_summary(updated),
        "claim": updated,
        "last_action": _action("adjudicate_claim", "claim", str(claim.get("id", "")),
                               _claim_route(claim), f"{claim.get('claim_number')} {decision}"),
        "quick_actions": _claim_actions(updated, ctx.exec_ctx.role),
    }


@handles("issue_claim_payout")
async def _issue_claim_payout(args: dict, ctx: Ctx) -> dict:
    claim = await _resolve_claim(args, ctx)
    status = _claim_status(claim)
    if status not in ("Approved", "Partial Approval"):
        return {
            "success": False,
            "error": (
                f"`{claim.get('claim_number')}` is **{status}** — payouts can only be issued from "
                "Approved or Partial Approval."
            ),
            "quick_actions": _claim_actions(claim, ctx.exec_ctx.role),
        }
    if _claim_doc_count(claim) == 0:
        return {
            "success": False,
            "error": f"`{claim.get('claim_number')}` has no documents on file — disbursement is blocked.",
            "quick_actions": [_upload_action(claim, d) for d in _claim_docs_missing(claim)[:3]],
        }

    max_allowed = float(claim.get("approved_amount") or 0) or float(claim.get("submitted_amount") or 0)
    amount = _as_float(args.get("amount")) or max_allowed
    if amount > max_allowed:
        return {
            "success": False,
            "error": f"PKR {amount:,.0f} exceeds the approved PKR {max_allowed:,.0f}.",
            "quick_actions": [
                {"label": f"Disburse PKR {max_allowed:,.0f}", "actionType": "submit",
                 "payload": f"Issue claim payout for {_claim_ref(claim)} of {max_allowed:.0f} by Bank Transfer"},
            ],
        }

    method = args.get("method") or "Bank Transfer"
    body: dict[str, Any] = {"amount": float(amount), "method": method}
    if args.get("reference_number"):
        body["reference_number"] = args["reference_number"]
    if args.get("notes"):
        body["notes"] = args["notes"]

    res = await ctx.client.post(_claims(ctx, f"/{claim['id']}/payout"), json=body)
    res.raise_for_status()
    payout = res.json()

    refreshed = await ctx.client.get(_claims(ctx, f"/{claim['id']}"))
    refreshed.raise_for_status()
    updated = refreshed.json()

    return {
        "success": True,
        "message": (
            f"Disbursed **PKR {float(amount):,.0f}** on `{claim.get('claim_number')}` via {method} — "
            f"reference `{payout.get('reference_number')}`. The claim is now **Settled**."
        ),
        "claim": updated,
        "payout": payout,
        "last_action": _action("issue_claim_payout", "claim", str(claim.get("id", "")),
                               _claim_route(claim), f"PKR {float(amount):,.0f} disbursed on {claim.get('claim_number')}"),
        "quick_actions": _claim_actions(updated, ctx.exec_ctx.role),
    }


@handles("refer_claim_to_reinsurance")
async def _refer_claim_to_reinsurance(args: dict, ctx: Ctx) -> dict:
    claim = await _resolve_claim(args, ctx)
    if claim.get("reinsurance_referral_id"):
        return {
            "success": True,
            "message": f"`{claim.get('claim_number')}` already has a reinsurance recovery referral open.",
            "claim": claim,
            "quick_actions": _claim_actions(claim, ctx.exec_ctx.role),
        }
    res = await ctx.client.post(_claims(ctx, f"/{claim['id']}/reinsurance-refer"))
    res.raise_for_status()
    payload = res.json()
    coverage = float(claim.get("coverage_amount") or 0)
    ceded = max(0.0, coverage - CLAIM_RETENTION_LIMIT)

    return {
        "success": True,
        "message": (
            f"Opened a facultative recovery referral on `{claim.get('claim_number')}` — "
            f"sum assured PKR {coverage:,.0f}, retained PKR {min(coverage, CLAIM_RETENTION_LIMIT):,.0f}, "
            f"ceded PKR {ceded:,.0f}. The claim is now **Reinsurance Referred**."
        ),
        "claim": {**claim, "status": "Reinsurance Referred", "reinsurance_referral_id": payload.get("reinsurance_referral_id")},
        "last_action": _action("refer_claim_to_reinsurance", "claim", str(claim.get("id", "")),
                               _claim_route(claim), f"{claim.get('claim_number')} referred to reinsurance"),
        "quick_actions": [
            {"label": "Open Post-Underwriting", "actionType": "navigate", "payload": "post-underwriting"},
            {"label": "Open claim file", "actionType": "navigate", "payload": _claim_route(claim)},
            {"label": "Show claims summary", "actionType": "submit", "payload": "Show the claims dashboard"},
        ],
    }


def _suggested_referral_reasons(claim: dict) -> list[str]:
    """The reasons that actually apply to THIS claim, so the chips are a real
    recommendation rather than the full menu every time."""
    reasons: list[str] = []
    if claim.get("is_contestable"):
        reasons.append(CLAIM_REFERRAL_REASONS[0])
        if _claim_doc_count(claim):
            reasons.append(CLAIM_REFERRAL_REASONS[1])
    amount = float(claim.get("submitted_amount") or 0)
    if amount > CLAIM_MANAGER_THRESHOLD:
        reasons.append(CLAIM_REFERRAL_REASONS[2])
    if amount > CLAIM_RETENTION_LIMIT or claim.get("reinsurance_referral_id"):
        reasons.append(CLAIM_REFERRAL_REASONS[3])
    return reasons or [CLAIM_REFERRAL_REASONS[0]]


@handles("refer_claim_to_underwriting")
async def _refer_claim_to_underwriting(args: dict, ctx: Ctx) -> dict:
    claim = await _resolve_claim(args, ctx)
    reason = (args.get("referral_reason") or "").strip()
    if not reason:
        suggested = _suggested_referral_reasons(claim)
        return {
            "success": False,
            "error": (
                f"Why is `{claim.get('claim_number')}` going back to underwriting? "
                "Based on the file, these apply:"
            ),
            "quick_actions": [
                {"label": r.split(" (")[0], "actionType": "submit",
                 "payload": f"Refer claim {_claim_ref(claim)} to underwriting for {r}"}
                for r in suggested[:3]
            ] + [
                {"label": "All applicable reasons", "actionType": "submit",
                 "payload": f"Refer claim {_claim_ref(claim)} to underwriting for {'; '.join(suggested)}"},
            ],
        }

    body: dict[str, Any] = {"referral_reason": reason}
    if args.get("notes"):
        body["notes"] = args["notes"]
    res = await ctx.client.post(_claims(ctx, f"/{claim['id']}/re-underwrite"), json=body)
    res.raise_for_status()
    updated = {**claim, **res.json()}

    # A claim on the claims-management workflow reports where it now stands there (Decision — awaiting
    # underwriting, with the Claim UW case) and that workflow's next moves, not the register's status path.
    if claim.get("policy_id"):
        from claim_workflow_tools import _base, _result
        ws_res = await ctx.client.get(_base(ctx, str(claim["policy_id"]), str(claim["id"])))
        if ws_res.status_code == 200:
            out = _result(ws_res.json(), str(claim["policy_id"]),
                          f"`{claim.get('claim_number')}` referred to the Underwriting department. Trigger: {reason}", "refer_claim_to_underwriting")
            return {**out, "claim": updated}

    return {
        "success": True,
        "message": (
            f"`{claim.get('claim_number')}` referred to underwriting — **Re-Underwriting Required**.\n"
            f"Trigger: {reason}\n\nUnderwriting now decides whether the risk stands as written."
        ),
        "claim": updated,
        "last_action": _action("refer_claim_to_underwriting", "claim", str(claim.get("id", "")),
                               _claim_route(claim), f"{claim.get('claim_number')} referred to underwriting"),
        "quick_actions": _claim_actions(updated, ctx.exec_ctx.role),
    }


_UW_RESOLUTION_LABELS = {
    "APPROVE_CONTINUE": "the risk stands as written — claim returns to investigation",
    "APPROVE_WITH_EXCLUSION": "approved with a condition-exclusion rider attached",
    "APPROVE_WITH_LOADING": "approved with an extra-mortality loading applied",
    "DECLINE_NON_DISCLOSURE": "**declined for material non-disclosure**",
}

_UW_DEFAULT_NOTES = {
    "APPROVE_CONTINUE": "Technical re-underwriting audit found no material non-disclosure; original terms stand and the claim returns to investigation.",
    "APPROVE_WITH_EXCLUSION": "Re-underwriting confirms an undisclosed condition; current claim admitted and a specific-condition exclusion rider is endorsed onto the policy.",
    "APPROVE_WITH_LOADING": "Re-underwriting establishes a higher risk class than originally rated; claim admitted with a retrospective extra-mortality loading applied.",
    "DECLINE_NON_DISCLOSURE": "Re-underwriting establishes material non-disclosure at proposal stage within the contestability window; the claim is declined and the contract voided ab initio.",
}


@handles("resolve_claim_underwriting")
async def _resolve_claim_underwriting(args: dict, ctx: Ctx) -> dict:
    claim = await _resolve_claim(args, ctx)
    if _claim_status(claim) != "Re-Underwriting Required":
        return {
            "success": False,
            "error": (
                f"`{claim.get('claim_number')}` is **{_claim_status(claim)}** — there is no open "
                "re-underwriting referral to resolve."
            ),
            "quick_actions": _claim_actions(claim, ctx.exec_ctx.role),
        }

    decision = (args.get("decision") or "").strip().upper()
    if decision not in _UW_RESOLUTION_LABELS:
        return {
            "success": False,
            "error": f"What is underwriting's verdict on `{claim.get('claim_number')}`?",
            "quick_actions": _claim_actions(claim, ctx.exec_ctx.role),
        }

    notes = (args.get("decision_notes") or "").strip()
    if not notes:
        return {"success": False, "message": "Provide your rationale as Claims Manager before recording the final claim-underwriting decision."}
    res = await ctx.client.post(
        _claims(ctx, f"/{claim['id']}/resolve-underwriting"),
        json={"decision": decision, "decision_notes": notes},
    )
    res.raise_for_status()
    updated = {**claim, **res.json()}

    return {
        "success": True,
        "message": (
            f"Underwriting resolved `{claim.get('claim_number')}` — {_UW_RESOLUTION_LABELS[decision]}.\n"
            f"> {notes}\n\n" + _claim_summary(updated)
        ),
        "claim": updated,
        "last_action": _action("resolve_claim_underwriting", "claim", str(claim.get("id", "")),
                               _claim_route(claim), f"{claim.get('claim_number')} underwriting resolved"),
        "quick_actions": _claim_actions(updated, ctx.exec_ctx.role),
    }


@handles("upload_claim_document")
async def _upload_claim_document(args: dict, ctx: Ctx) -> dict:
    """Resolve the claim server-side, then hand the actual upload to the
    browser — it is the only place holding the File object."""
    claim = await _resolve_claim(args, ctx)
    return {
        "__client_execute__": True,
        "kind": "client_execute",
        "tool_call": {
            "name": "upload_claim_document",
            "args": {
                "claim_id": str(claim.get("id") or ""),
                "claim_number": claim.get("claim_number") or "",
                "document_type": args.get("document_type") or "Hospital Bill",
            },
        },
    }


# Group Life / Takaful tools live in their own module (GROUP_LIFE_PLAN.md Phase 3)
# and register themselves into _HANDLERS on import. Kept at the very end so the
# names group_tools imports from this module already exist.
import group_tools  # noqa: E402,F401
import evidence_tools  # noqa: E402,F401
import support_tools  # noqa: E402,F401
import servicing_tools  # noqa: E402,F401
import service_desk_tools  # noqa: E402,F401
import workflow_tools  # noqa: E402,F401
import claim_workflow_tools  # noqa: E402,F401
import finance_tools  # noqa: E402,F401
import commission_tools  # noqa: E402,F401
import profile_risk_tools  # noqa: E402,F401
import specialist_review_tools  # noqa: E402,F401
import servicing_operations  # noqa: E402,F401
import underwriting_operations  # noqa: E402,F401
import desk_operations  # noqa: E402,F401


@handles("search_capabilities")
async def _search_capabilities(args: dict, ctx: Ctx) -> dict:
    from skills.registry import search
    results = search(str(args.get("query") or "")[:500], ctx.exec_ctx.role, ctx.exec_ctx.platform, args.get("domain"))
    return {"success": True, "capabilities": results, "message": "Load a matching capability with get_capability_schema." if results else
            "No authorized matching capability is registered. Use a supported alternative or ask an authorized colleague in the owning workspace."}


@handles("get_capability_schema")
async def _get_capability_schema(args: dict, ctx: Ctx) -> dict:
    from skills.registry import schema
    return schema(str(args.get("capability_id") or ""), ctx.exec_ctx.role, ctx.exec_ctx.platform)

from capability_tools import register_handlers as register_capability_handlers
register_capability_handlers()
