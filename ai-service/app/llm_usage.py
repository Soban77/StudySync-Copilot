"""Normalized, best-effort LLM usage capture for a single StudySpace turn."""

from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, AsyncIterator, Iterator

from app.config import price_for

logger = logging.getLogger(__name__)

USAGE_STAGES = {
    "router", "fallback", "query_rewriter", "answer", "grader", "quiz_gen", "repair",
}
USAGE_STATUSES = {"ok", "repair_retry", "timeout", "schema_error", "aborted"}


@dataclass
class UsageContext:
    room_id: str
    participant_id: str | None = None
    turn_id: str | None = None
    stage_calls: dict[str, int] = field(default_factory=dict)

    def call_id(self, stage: str) -> str:
        sequence = self.stage_calls.get(stage, 0) + 1
        self.stage_calls[stage] = sequence
        if self.turn_id:
            key = f"studyspace:{self.room_id}:{self.participant_id or ''}:{self.turn_id}:{stage}:{sequence}"
            return str(uuid.uuid5(uuid.NAMESPACE_URL, key))
        return str(uuid.uuid4())


_current_context: contextvars.ContextVar[UsageContext | None] = contextvars.ContextVar(
    "studyspace_llm_usage_context", default=None,
)


@contextmanager
def usage_scope(room_id: str, participant_id: str | None = None, turn_id: str | None = None) -> Iterator[None]:
    token = _current_context.set(UsageContext(room_id, participant_id, turn_id))
    try:
        yield
    finally:
        _current_context.reset(token)


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        pieces: list[str] = []
        for part in value:
            if isinstance(part, dict):
                text = part.get("text") or part.get("content")
                if isinstance(text, str):
                    pieces.append(text)
        return "".join(pieces)
    return ""


def _int(value: Any) -> int | None:
    try:
        parsed = int(value)
        return max(0, parsed)
    except (TypeError, ValueError, OverflowError):
        return None


def normalize_usage(response: Any) -> dict[str, int] | None:
    """Read LangChain usage_metadata or provider token_usage into one shape."""
    candidates: list[dict[str, Any]] = []
    usage_metadata = getattr(response, "usage_metadata", None)
    if isinstance(usage_metadata, dict):
        candidates.append(usage_metadata)
    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        for key in ("token_usage", "usage"):
            item = metadata.get(key)
            if isinstance(item, dict):
                candidates.append(item)
    for candidate in candidates:
        input_tokens = _int(candidate.get("input_tokens", candidate.get("prompt_tokens")))
        output_tokens = _int(candidate.get("output_tokens", candidate.get("completion_tokens")))
        if input_tokens is None and output_tokens is None:
            continue
        input_details = candidate.get("input_token_details", candidate.get("prompt_tokens_details", {}))
        output_details = candidate.get("output_token_details", candidate.get("completion_tokens_details", {}))
        input_details = input_details if isinstance(input_details, dict) else {}
        output_details = output_details if isinstance(output_details, dict) else {}
        cached = _int(input_details.get("cache_read", input_details.get("cached_tokens")))
        if cached is None:
            cached = _int(candidate.get("cached_tokens")) or 0
        reasoning = _int(output_details.get("reasoning", output_details.get("reasoning_tokens")))
        if reasoning is None:
            reasoning = _int(candidate.get("reasoning_tokens")) or 0
        return {
            "input_tokens": input_tokens or 0,
            "output_tokens": output_tokens or 0,
            "cached_tokens": cached,
            "reasoning_tokens": reasoning,
        }
    return None


def estimate_tokens(text: str) -> int:
    # Conservative, dependency-free fallback used only when provider usage is absent.
    return max(0, (len(text) + 3) // 4)


def stream_usage_options(model_type: Any) -> dict[str, bool]:
    """Enable provider usage in streams only when the installed model exposes it."""
    fields = getattr(model_type, "model_fields", None)
    if not isinstance(fields, dict):
        fields = getattr(model_type, "__fields__", None)
    return {"stream_usage": True} if isinstance(fields, dict) and "stream_usage" in fields else {}


def _input_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))
    except Exception:
        return str(value)


def _status_for_error(error: BaseException) -> str:
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)) or "timeout" in type(error).__name__.lower():
        return "timeout"
    if isinstance(error, (ValueError, json.JSONDecodeError)):
        return "schema_error"
    return "aborted"


def _event_payload(
    *, context: UsageContext, call_id: str, stage: str, model: str,
    status: str, prompt_text: str, output_text: str, usage: dict[str, int] | None,
) -> dict[str, Any]:
    if stage not in USAGE_STAGES:
        raise ValueError(f"Unsupported LLM usage stage: {stage}")
    if status not in USAGE_STATUSES:
        status = "aborted"
    tokens = usage or {
        "input_tokens": estimate_tokens(prompt_text),
        "output_tokens": estimate_tokens(output_text),
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }
    pricing = price_for("groq", model)
    estimated_cost = Decimal("0")
    pricing_version = None
    if pricing:
        pricing_version = pricing.version
        estimated_cost = (
            Decimal(tokens["input_tokens"]) * Decimal(str(pricing.input_usd_per_million))
            + Decimal(tokens["output_tokens"]) * Decimal(str(pricing.output_usd_per_million))
        ) / Decimal(1_000_000)
    return {
        "id": str(uuid.uuid4()),
        "room_id": context.room_id,
        "participant_id": context.participant_id,
        "turn_id": context.turn_id,
        "call_id": call_id,
        "stage": stage,
        "provider": "groq",
        "model": model,
        "pricing_version": pricing_version,
        "status": status,
        **tokens,
        "provider_cost_usd": None,
        "estimated_cost_usd": estimated_cost.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP),
        # Token metadata can be exact, but list-price multiplication remains an estimate.
        "is_estimated": True,
    }


def persist_usage_event(payload: dict[str, Any]) -> None:
    """Append an event and ignore duplicate call IDs on reconnect/retry replay."""
    from app.postgres import connect_postgres

    with connect_postgres() as connection:
        connection.execute(
            """INSERT INTO llm_usage_events
               (id, room_id, participant_id, turn_id, call_id, stage, provider, model,
                pricing_version, status, input_tokens, output_tokens, cached_tokens,
                reasoning_tokens, provider_cost_usd, estimated_cost_usd, is_estimated)
               VALUES (%(id)s, %(room_id)s, %(participant_id)s, %(turn_id)s, %(call_id)s,
                %(stage)s, %(provider)s, %(model)s, %(pricing_version)s, %(status)s,
                %(input_tokens)s, %(output_tokens)s, %(cached_tokens)s, %(reasoning_tokens)s,
                %(provider_cost_usd)s, %(estimated_cost_usd)s, %(is_estimated)s)
               ON CONFLICT (call_id) DO NOTHING""",
            payload,
        )


async def _persist(context: UsageContext | None, **values: Any) -> None:
    if context is None:
        return
    payload = _event_payload(context=context, **values)
    try:
        await asyncio.to_thread(persist_usage_event, payload)
    except Exception:
        # Usage instrumentation must never break a learner turn. The event is logged
        # so operators can see why the dashboard may undercount during DB outages.
        logger.exception("Could not persist LLM usage event (call_id=%s stage=%s)", payload["call_id"], payload["stage"])


async def invoke_llm(model: Any, input_value: Any, *, stage: str, success_status: str = "ok") -> Any:
    context = _current_context.get()
    model_name = str(getattr(model, "model_name", None) or getattr(model, "model", None) or "unknown")
    call_id = context.call_id(stage) if context else str(uuid.uuid4())
    prompt_text = _input_text(input_value)
    output = ""
    usage = None
    status = success_status
    try:
        response = await model.ainvoke(input_value)
        output = _content_text(getattr(response, "content", ""))
        usage = normalize_usage(response)
        return response
    except BaseException as error:
        status = _status_for_error(error)
        raise
    finally:
        await _persist(context, call_id=call_id, stage=stage, model=model_name, status=status,
                       prompt_text=prompt_text, output_text=output, usage=usage)


async def stream_llm(chain: Any, input_value: Any, *, stage: str, model_name: str) -> AsyncIterator[Any]:
    context = _current_context.get()
    call_id = context.call_id(stage) if context else str(uuid.uuid4())
    prompt_text = _input_text(input_value)
    output_parts: list[str] = []
    usage = None
    status = "ok"
    try:
        async for chunk in chain.astream(input_value):
            output_parts.append(_content_text(getattr(chunk, "content", "")))
            chunk_usage = normalize_usage(chunk)
            if chunk_usage:
                usage = chunk_usage
            yield chunk
    except BaseException as error:
        status = "aborted" if isinstance(error, asyncio.CancelledError) else _status_for_error(error)
        raise
    finally:
        await _persist(context, call_id=call_id, stage=stage, model=model_name, status=status,
                       prompt_text=prompt_text, output_text="".join(output_parts), usage=usage)
