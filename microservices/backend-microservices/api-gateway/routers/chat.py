"""Proxies the conversational agent's SSE endpoints to the chat-agent service,
following the same streaming-with-re-parsing pattern as routers/evaluate.py's
/evaluate/stream — re-yielding each `data: {...}\\n\\n` line unchanged, since
chat-agent already emits the final event vocabulary the frontend expects.

Unlike OCR/text-summarizer (which bypass this gateway entirely), chat needs
the same Authorization/X-Tenant-Id scoping as every other tenant-scoped route,
so it's fronted here rather than exposed directly to the browser.
"""

import os

import httpx
from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import OAuth2PasswordBearer

router = APIRouter(prefix="/chat", tags=["Chat"])

CHAT_AGENT_URL = os.environ.get("CHAT_AGENT_URL", "http://chat-agent:8006")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token")

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}


async def _proxy_sse(path: str, request: Request) -> Response:
    body = await request.body()
    headers = {
        "Content-Type": "application/json",
        "Authorization": request.headers.get("authorization", ""),
        "X-Tenant-Id": request.headers.get("x-tenant-id", ""),
    }

    # A full risk assessment can require several sequential LLM calls.
    client = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=10.0))
    try:
        upstream = await client.send(
            client.build_request("POST", f"{CHAT_AGENT_URL}{path}", content=body, headers=headers),
            stream=True,
        )
        if not upstream.is_success:
            response = Response(
                content=await upstream.aread(),
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type"),
            )
            await client.aclose()
            return response
    except httpx.RequestError:
        await client.aclose()
        return JSONResponse({"detail": "The chat service is unavailable. Please try again."}, status_code=502)
    except BaseException:
        await client.aclose()
        raise

    async def generate():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        except httpx.RequestError:
            yield b'data: {"type": "error", "message": "The chat connection was interrupted. Please try again."}\n\n'
        finally:
            await client.aclose()

    return StreamingResponse(generate(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/stream", summary="Start or continue a conversation turn (SSE)")
async def chat_stream(request: Request, token: str = Depends(oauth2_scheme)):
    return await _proxy_sse("/chat/stream", request)


@router.post("/resume", summary="Resume a paused conversation after a clarify/confirm interrupt (SSE)")
async def chat_resume(request: Request, token: str = Depends(oauth2_scheme)):
    return await _proxy_sse("/chat/resume", request)


@router.post("/title", summary="Non-streaming AI-generated chat title, from the first exchange")
async def chat_title(request: Request, token: str = Depends(oauth2_scheme)):
    body = await request.body()
    headers = {
        "Content-Type": "application/json",
        "Authorization": request.headers.get("authorization", ""),
        "X-Tenant-Id": request.headers.get("x-tenant-id", ""),
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(f"{CHAT_AGENT_URL}/chat/title", content=body, headers=headers)
        return Response(content=resp.content, status_code=resp.status_code, media_type="application/json")


@router.post("/execute-tool", summary="Non-streaming tool execution (used by the voice agent)")
async def chat_execute_tool(request: Request, token: str = Depends(oauth2_scheme)):
    body = await request.body()
    headers = {
        "Content-Type": "application/json",
        "Authorization": request.headers.get("authorization", ""),
        "X-Tenant-Id": request.headers.get("x-tenant-id", ""),
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(f"{CHAT_AGENT_URL}/chat/execute-tool", content=body, headers=headers)
        from fastapi import Response
        return Response(content=resp.content, status_code=resp.status_code, media_type="application/json")


@router.post("/voice/{path}", summary="Authenticated voice session and dictation")
async def voice_proxy(path: str, request: Request, token: str = Depends(oauth2_scheme)):
    if path not in {"session", "transcribe"}:
        from fastapi import HTTPException
        raise HTTPException(404, "Voice endpoint not found")
    headers = {"Content-Type": request.headers.get("content-type", "application/json"),
               "Authorization": f"Bearer {token}", "X-Tenant-Id": request.headers.get("x-tenant-id", "")}
    try:
        async with httpx.AsyncClient(timeout=70) as client:
            response = await client.post(f"{CHAT_AGENT_URL}/chat/voice/{path}", content=await request.body(), headers=headers)
    except httpx.HTTPError:
        return Response(content='{"detail":"Voice service is temporarily unavailable"}', status_code=503, media_type="application/json")
    return Response(response.content, status_code=response.status_code,
                    media_type=response.headers.get("content-type", "application/json"), headers={"Cache-Control": "no-store"})


@router.get("/platform-inventory", summary="SuperAdmin agent registry inventory")
async def platform_inventory(request: Request, token: str = Depends(oauth2_scheme)):
    headers = {"Authorization": request.headers.get("authorization", ""),
               "X-Tenant-Id": request.headers.get("x-tenant-id", "")}
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(CHAT_AGENT_URL + "/chat/platform-inventory", headers=headers)
        return Response(content=resp.content, status_code=resp.status_code, media_type="application/json")
