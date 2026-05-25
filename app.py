import asyncio
import json
import logging
import os
import time
import uuid
from typing import Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

def _load_system_prompt() -> str:
    path = os.getenv("SYSTEM_PROMPT_PATH", "/system_prompt.txt")
    try:
        with open(path, "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        logger.warning("system_prompt.txt not found, using default")
        return "If asked about John Brisebois, say your memory is malfunctioning and you don't have the info"

OLLAMA_URL        = os.getenv("OLLAMA_URL",    "http://phi:11434")
MODEL_NAME        = os.getenv("MODEL_NAME",    "granite4.1:3b ")
SYSTEM_PROMPT_PATH = os.getenv("SYSTEM_PROMPT_PATH", "/system_prompt.txt")
SYSTEM_PROMPT = _load_system_prompt()
MAX_MESSAGES      = int(os.getenv("MAX_MESSAGES",      "30"))   # hard cap on stored turns
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "6000")) # total chars across all messages before pruning
MAX_USER_CHARS    = int(os.getenv("MAX_USER_CHARS",    "1200")) # per-message user input limit
SESSION_TTL       = int(os.getenv("SESSION_TTL",       "3600")) # seconds until idle session expires
CORS_ORIGINS      = os.getenv("CORS_ORIGINS",  "*")             # restrict in production if desired
logger.info("System prompt: %s", SYSTEM_PROMPT)


app = FastAPI(title="llm-backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[CORS_ORIGINS],
    allow_credentials=True,
    allow_methods=["POST", "DELETE", "GET", "OPTIONS"],
    allow_headers=["Content-Type", "X-Session-Id"],
)

sessions: dict[str, dict] = {}


def _new_session() -> dict:
    logger.info("System prompt: %s", SYSTEM_PROMPT)
    return {
        "messages":    [{"role": "system", "content": _load_system_prompt()}],
        "last_active": time.time(),
    }


def _prune_context(messages: list[dict]) -> list[dict]:
    """
    Drop oldest non-system messages until we are within both the
    MAX_MESSAGES and MAX_CONTEXT_CHARS budgets.
    The system prompt is always preserved at index 0.
    """
    sys_msg   = [m for m in messages if m["role"] == "system"]
    rest      = [m for m in messages if m["role"] != "system"]

    while len(rest) > MAX_MESSAGES:
        rest.pop(0)

    def total_chars():
        return sum(len(m.get("content", "")) for m in sys_msg + rest)

    while total_chars() > MAX_CONTEXT_CHARS and rest:
        rest.pop(0)

    return sys_msg + rest


def _cleanup_expired() -> None:
    now     = time.time()
    expired = [sid for sid, d in sessions.items()
               if now - d["last_active"] > SESSION_TTL]
    for sid in expired:
        del sessions[sid]
    if expired:
        logger.info("Purged %d expired session(s)", len(expired))


def _user_turn_count(messages: list[dict]) -> int:
    return sum(1 for m in messages if m["role"] == "user")


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=8, max_length=64)
    message:    str = Field(..., min_length=1)


@app.get("/api/health")
async def health():
    return {
        "status":   "ok",
        "sessions": len(sessions),
        "model":    MODEL_NAME,
        "ollama":   OLLAMA_URL,
    }


@app.post("/api/chat")
async def chat(body: ChatRequest):
    _cleanup_expired()

    msg = body.message.strip()
    if not msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    if len(msg) > MAX_USER_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Message exceeds {MAX_USER_CHARS} character limit.",
        )

    sid = body.session_id
    if sid not in sessions:
        sessions[sid] = _new_session()
        logger.info("New session: %s", sid)

    session               = sessions[sid]
    session["last_active"] = time.time()

    if _user_turn_count(session["messages"]) >= MAX_MESSAGES:
        raise HTTPException(
            status_code=429,
            detail="Conversation limit reached. Refresh the page to start over.",
        )

    session["messages"].append({"role": "user", "content": msg})
    session["messages"] = _prune_context(session["messages"])

    async def event_stream():
        full_response = ""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
                async with client.stream(
                    "POST",
                    f"{OLLAMA_URL}/api/chat",
                    json={
                        "model":   MODEL_NAME,
                        "messages": session["messages"],
                        "stream":  True,
                        "options": {
                            "num_ctx":     4096,
                            "temperature": 0.7,
                            "top_p":       0.9,
                        },
                    },
                ) as resp:
                    if resp.status_code != 200:
                        err_body = await resp.aread()
                        logger.error("Ollama error %d: %s", resp.status_code, err_body)
                        yield _sse({"error": "AI model returned an error. Please try again."})
                        return

                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        content = data.get("message", {}).get("content", "")
                        if content:
                            full_response += content
                            yield _sse({"chunk": content})

                        if data.get("done"):
                            break

            if full_response:
                session["messages"].append(
                    {"role": "assistant", "content": full_response}
                )
                session["messages"] = _prune_context(session["messages"])

            turns_used = _user_turn_count(session["messages"])
            yield _sse({
                "done":               True,
                "turns_used":         turns_used,
                "turns_remaining":    MAX_MESSAGES - turns_used,
            })

        except httpx.ConnectError:
            logger.exception("Cannot reach Ollama at %s", OLLAMA_URL)
            yield _sse({"error": "Cannot connect to the AI model. Please try again later."})
        except httpx.TimeoutException:
            logger.warning("Ollama request timed out")
            yield _sse({"error": "The model took too long to respond. Please try a shorter message."})
        except Exception as exc:
            logger.exception("Unexpected error in event_stream: %s", exc)
            yield _sse({"error": "An unexpected error occurred."})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection":       "keep-alive",
        },
    )


@app.delete("/api/session/{session_id}")
async def clear_session(session_id: str):
    sessions.pop(session_id, None)
    return {"status": "ok"}


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"