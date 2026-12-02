import logging
import os
from pathlib import Path
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, HTTPException
from google import genai
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlmodel.ext.asyncio.session import AsyncSession

from database import get_session
from routers.auth import _get_current_user, _role_name, oauth2_scheme
from routers.llm_config import _extract_reply, resolved_providers
from services.report_llm import build_json_request

log = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["agent"])
SOP_DIR = Path(__file__).resolve().parents[1] / "agent-scenarios"


class SuggestActionRequest(BaseModel):
    context: str
    tenant_id: UUID


class SuggestActionResponse(BaseModel):
    suggested_actions: list[str] = Field(default_factory=list)
    rationale: str


async def _sop_documents(db: AsyncSession, req: SuggestActionRequest, primary: dict):
    if os.getenv("DISABLE_PGVECTOR", "false").lower() != "true":
        # Indexed embeddings were generated with Gemini. Use text ranking for
        # other providers so an OpenAI primary never depends on a Gemini key.
        rows = (await db.execute(text("""
            SELECT title, content
            FROM agent_knowledge_base
            WHERE tenant_id IS NULL OR tenant_id = :tenant_id
            ORDER BY ts_rank(
                to_tsvector('english', title || ' ' || content),
                plainto_tsquery('english', :context)
            ) DESC, title, id
            LIMIT 2
        """), {"tenant_id": req.tenant_id, "context": req.context})).all()
        if rows and primary["provider"] == "gemini":
            try:
                async with genai.Client(api_key=primary["api_key"]).aio as client:
                    embedding = await client.models.embed_content(
                        model="models/gemini-embedding-001", contents=req.context,
                    )
                vector = "[" + ",".join(str(value) for value in embedding.embeddings[0].values) + "]"
                ranked = (await db.execute(text("""
                    SELECT title, content
                    FROM agent_knowledge_base
                    WHERE (tenant_id IS NULL OR tenant_id = :tenant_id) AND embedding IS NOT NULL
                    ORDER BY embedding <=> CAST(CAST(:vector AS text) AS vector)
                    LIMIT 2
                """), {"tenant_id": req.tenant_id, "vector": vector})).all()
                return ranked or rows
            except (genai.errors.APIError, httpx.HTTPError, IndexError, TypeError) as exc:
                log.warning("Copilot SOP embedding unavailable (%s); using text ranking.", type(exc).__name__)
        if rows:
            return rows
    return [
        (path.stem.replace("_", " ").title(), path.read_text(encoding="utf-8"))
        for path in sorted(SOP_DIR.glob("*.md"))
    ]


def _environment_providers() -> list[dict]:
    providers = []
    for provider, key_var, model_var, default_model in (
        ("gemini", "GEMINI_API_KEY", "GEMINI_MODEL", "gemini-2.5-flash"),
        ("openai", "OPENAI_API_KEY", "OPENAI_FALLBACK_MODEL", "gpt-4o-mini"),
        ("anthropic", "ANTHROPIC_API_KEY", "ANTHROPIC_FALLBACK_MODEL", "claude-sonnet-4-5"),
    ):
        if key := os.getenv(key_var):
            providers.append({"provider": provider, "model": os.getenv(model_var, default_model), "api_key": key})
    return providers


@router.post("/suggest-actions", response_model=SuggestActionResponse)
async def suggest_actions(
    req: SuggestActionRequest,
    db: AsyncSession = Depends(get_session),
    token: str = Depends(oauth2_scheme),
):
    user = await _get_current_user(token, db)
    if not user.is_active:
        raise HTTPException(403, "This account is inactive.")
    if user.tenant_id != req.tenant_id and await _role_name(user, db) != "SuperAdmin":
        raise HTTPException(403, "You do not have access to this tenant.")

    providers = await resolved_providers(db) or _environment_providers()
    if not providers:
        return SuggestActionResponse(rationale="No AI provider is configured for suggestions.")
    rows = await _sop_documents(db, req, providers[0])
    if not rows:
        return SuggestActionResponse(rationale="No relevant knowledge base found.")
    docs_text = "\n\n".join(f"--- {title} ---\n{content}" for title, content in rows)
    prompt = f"""
You are the Next-Best-Action logic engine for an Insurance Agent Copilot.
Given the current CONTEXT of the user's interaction and the Standard Operating Procedures (SOPs),
determine the user's current STATE and suggest up to 4 applicable next steps.

CRITICAL RULES:
1. STATE AWARENESS: Analyze what the user or agent JUST accomplished in the context.
2. FORWARD PROGRESSION: If the user just completed a step (e.g. running a risk assessment or viewing an explainability report), you MUST suggest the absolute logical NEXT steps (e.g. generating a summary, approving/rejecting).
3. DO NOT REGRESS: NEVER suggest a step that was just completed. NEVER suggest pre-requisite steps for a task that has already been accomplished (e.g. if the explainability report is being viewed, the risk assessment is already done, do NOT suggest uploading CNICs or running the assessment again).
4. USER CONFIDENCE: Your suggestions must feel intelligent and hyper-aware of the workflow context to build user trust.
5. RELEVANCE: Use only steps supported by a matching SOP scenario. If none applies, return an empty suggested_actions list and explain why in the rationale.

--- SOPs (RAG Context) ---
{docs_text}
--------------------------

--- CURRENT USER CONTEXT ---
{req.context}
----------------------------

Respond ONLY with a valid JSON object in the following format:
{{
  "suggested_actions": ["Action 1 Label", "Action 2 Label", "Action 3 Label"],
  "rationale": "Brief internal explanation of why these actions were chosen based on the state."
}}
"""

    quota_limited = False
    async with httpx.AsyncClient(timeout=45.0) as client:
        for entry in providers:
            provider, model = entry["provider"], entry["model"]
            try:
                request = build_json_request(provider, model, entry["api_key"], [], prompt, temperature=None)
                response = await client.post(**request)
                response.raise_for_status()
                result = SuggestActionResponse.model_validate_json(_extract_reply(provider, response.json()))
                result.suggested_actions = result.suggested_actions[:4]
                return result
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                quota_limited |= code == 429
                log.warning("Copilot suggestions provider %s (%s) returned HTTP %s.", provider, model, code)
            except (httpx.RequestError, ValueError) as exc:
                log.warning("Copilot suggestions provider %s (%s) failed (%s).", provider, model, type(exc).__name__)

    rationale = ("A suggestions provider reached its usage limit." if quota_limited
                 else "The configured AI providers could not generate suggestions.")
    return SuggestActionResponse(rationale=rationale)
