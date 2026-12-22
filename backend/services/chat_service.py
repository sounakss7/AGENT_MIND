"""
backend/services/chat_service.py
------------------------------
Stateless async service layer orchestrating:
  InputGuard -> Thread History Hydration -> Intent Routing ->
  Multi-Agent / Tool Execution (via asyncio.to_thread) ->
  OutputGuard -> Relational DB + Qdrant Vector Memory Persistence.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any, AsyncGenerator, Dict, List

try:
    from langchain_core.messages import AIMessage, BaseMessage, HumanMessage  # type: ignore
except ImportError:
    try:
        from langchain.schema import AIMessage, BaseMessage, HumanMessage  # type: ignore
    except ImportError:
        @dataclass
        class BaseMessage:  # type: ignore
            content: str = ""

        class HumanMessage(BaseMessage):  # type: ignore
            pass

        class AIMessage(BaseMessage):  # type: ignore
            pass

from backend.auth import AuthUser
from backend.config import Settings
from backend.database import ChatDatabase
from backend.schemas import ChatRequest, ChatResponse
from security_guard import audit_logger, input_guard, output_guard
from vector_memory import save_memory


def _hydrate_lc_history(db: ChatDatabase, thread_id: str, limit: int = 8) -> List[Any]:
    rows = db.list_messages(thread_id, limit=limit)
    history: List[Any] = []
    for row in rows[-6:]:
        if row["role"] == "user":
            history.append(HumanMessage(content=row["content"]))
        else:
            history.append(AIMessage(content=row["content"]))
    return history


def _serialize_image_result(img_res: Dict[str, Any]) -> str:
    if "error" in img_res:
        return img_res["error"]
    img = img_res.get("image")
    caption = img_res.get("caption", "Generated Image")
    if img is None:
        return caption
    try:
        buf = BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"![{caption}](data:image/png;base64,{b64})"
    except Exception:
        return caption


def _run_chat_sync(
    req: ChatRequest,
    user: AuthUser,
    settings: Settings,
    db: ChatDatabase,
) -> ChatResponse:
    # 1. Pre-routing InputGuard check
    guard = input_guard.validate(req.query)
    if not guard.passed:
        audit_logger.log(
            session_id=user.memory_session_id,
            event_type=guard.event_type,
            detail=guard.reason,
            findings=guard.findings,
        )
        thread = (
            db.get_thread(req.thread_id, user.user_id) if req.thread_id else None
        ) or db.create_thread(user.user_id, title="Blocked Request")
        msg = db.save_message(
            thread_id=thread["id"],
            role="assistant",
            content=f"[Response blocked: {guard.reason}]",
            route="blocked",
        )
        return ChatResponse(
            thread_id=thread["id"],
            message_id=msg["id"],
            route="blocked",
            routing_engine="input_guard",
            routing_latency_ms=0.0,
            answer=msg["content"],
            blocked=True,
            block_reason=guard.reason,
        )

    clean_query = guard.clean_text

    # 2. Thread resolution & DB history hydration
    thread = db.get_thread(req.thread_id, user.user_id) if req.thread_id else None
    if thread is None:
        thread = db.create_thread(user.user_id, title=clean_query[:60])
    history = _hydrate_lc_history(db, thread["id"])
    db.save_message(thread_id=thread["id"], role="user", content=clean_query)

    # 3. Intent Routing
    import agent

    if req.routing_mode == "self":
        route_info = agent.SelfRouter.route(clean_query, history=history)
        route = route_info["route"]
        routing_engine = route_info.get("engine", "self_router")
        routing_latency_ms = float(route_info.get("latency_ms", 0.0))
    else:
        t0 = time.perf_counter()
        route_res = agent.router(
            {
                "query": clean_query,
                "history": history,
                "session_id": user.memory_session_id,
                "routing_mode": req.routing_mode,
            },
            google_api_key=settings.google_api_key,
            groq_api_key=settings.groq_api_key,
            default_routing_mode=req.routing_mode,
        )
        route = route_res["route"]
        routing_engine = f"llm_{req.routing_mode}"
        routing_latency_ms = round((time.perf_counter() - t0) * 1000, 3)

    # 4. Route Execution
    winner_model = ""
    loser_model = ""
    loser_answer = ""
    judge_source = ""
    judgment = ""
    eval_scores: Dict[str, Any] = {}
    memory_text = ""

    if route == "image_generator":
        img_res = agent.image_generation_tool(
            clean_query,
            google_api_key=settings.google_api_key,
            pollinations_token=settings.pollinations_token,
        )
        raw_answer = _serialize_image_result(img_res)
        winner_model = "Pollinations AI"
    elif route == "web_search":
        raw_answer = agent.web_search_tool(
            clean_query,
            tavily_api_key=settings.tavily_api_key,
            google_api_key=settings.google_api_key,
        )
        winner_model = "Tavily Search + LLM"
        memory_text = raw_answer
    else:
        comp = agent.comparison_and_evaluation_tool(
            query=clean_query,
            history=history,
            google_api_key=settings.google_api_key,
            groq_api_key=settings.groq_api_key,
            mistral_api_key=settings.mistral_api_key,
            session_id=user.memory_session_id,
            deepseek_api_key=settings.deepseek_api_key,
            kimi_api_key=settings.kimi_api_key,
            candidate_a_type=req.candidate_a,
            candidate_b_type=req.candidate_b,
            judge_type=req.judge_type,
            enable_fallbacks=req.enable_fallbacks,
        )
        raw_answer = comp.get("winner_answer") or comp.get("display", "")
        winner_model = comp.get("winner_model", "")
        loser_model = comp.get("loser_model", "")
        loser_answer = comp.get("loser_answer", "")
        judge_source = comp.get("judge_source", "")
        judgment = comp.get("judgment", "")
        eval_scores = comp.get("eval_scores", {})
        memory_text = comp.get("memory_text", "")

    # 5. OutputGuard sanitization & persistence
    out_res = output_guard.validate(raw_answer)
    if out_res.event_type in ("OUTPUT_REDACTED", "OUTPUT_BLOCKED"):
        audit_logger.log(
            session_id=user.memory_session_id,
            event_type=out_res.event_type,
            detail=out_res.reason,
            findings=out_res.findings,
        )
    safe_answer = (
        out_res.clean_text
        if out_res.passed
        else "[Response blocked: generated content violated safety policy]"
    )

    saved_msg = db.save_message(
        thread_id=thread["id"],
        role="assistant",
        content=safe_answer,
        route=route,
        routing_latency_ms=routing_latency_ms,
        winner_model=winner_model,
        loser_model=loser_model,
        loser_content=loser_answer,
        judge_source=judge_source,
        eval_scores=eval_scores,
    )

    # Best-effort Qdrant long-term memory persistence (scoped to authenticated user)
    if out_res.passed and route != "image_generator":
        save_memory("user", clean_query, user.memory_session_id)
        if memory_text:
            save_memory("assistant", memory_text, user.memory_session_id)

    return ChatResponse(
        thread_id=thread["id"],
        message_id=saved_msg["id"],
        route=route,
        routing_engine=routing_engine,
        routing_latency_ms=routing_latency_ms,
        answer=safe_answer,
        winner_model=winner_model,
        loser_model=loser_model,
        loser_answer=loser_answer,
        judge_source=judge_source,
        judgment=judgment,
        eval_scores=eval_scores,
        blocked=not out_res.passed,
        block_reason="" if out_res.passed else out_res.reason,
    )


async def process_chat(
    req: ChatRequest,
    user: AuthUser,
    settings: Settings,
    db: ChatDatabase,
) -> ChatResponse:
    return await asyncio.to_thread(_run_chat_sync, req, user, settings, db)


async def stream_chat_sse(
    req: ChatRequest,
    user: AuthUser,
    settings: Settings,
    db: ChatDatabase,
) -> AsyncGenerator[str, None]:
    """Emit structured Server-Sent Events (SSE) for decoupled React/Next.js UIs."""
    try:
        res = await process_chat(req, user, settings, db)
        yield f"event: route\ndata: {json.dumps({'route': res.route, 'engine': res.routing_engine, 'latency_ms': res.routing_latency_ms})}\n\n"

        # Stream answer tokens in small word chunks
        words = res.answer.split(" ")
        chunk_size = 6
        for i in range(0, len(words), chunk_size):
            piece = (" " if i > 0 else "") + " ".join(words[i : i + chunk_size])
            yield f"event: token\ndata: {json.dumps({'text': piece})}\n\n"
            await asyncio.sleep(0)

        yield f"event: metadata\ndata: {json.dumps({'thread_id': res.thread_id, 'message_id': res.message_id, 'winner_model': res.winner_model, 'loser_model': res.loser_model, 'judge_source': res.judge_source, 'blocked': res.blocked})}\n\n"
        yield "event: done\ndata: {}\n\n"
    except Exception as exc:
        yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"
