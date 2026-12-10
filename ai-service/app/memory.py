import asyncio
import threading
from collections import OrderedDict
from typing import Any

from app.postgres import connect_postgres

MAX_CACHED_ROOMS = 256
MAX_TURNS_PER_ROOM = 4
MAX_MESSAGES_PER_ROOM = 8
MAX_MESSAGE_CHARS = 4_000
MAX_ROOM_CHARS = 12_000
HYDRATION_MESSAGE_LIMIT = 64

_cache: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
_cache_lock = threading.RLock()


def _bounded_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    window_turn_count = min(MAX_TURNS_PER_ROOM, MAX_MESSAGES_PER_ROOM // 2)
    bounded: list[dict[str, Any]] = []
    for turn in turns[-window_turn_count:]:
        bounded_turn: dict[str, Any] = {
            "user": turn["user"][-MAX_MESSAGE_CHARS:],
            "assistant": turn["assistant"][-MAX_MESSAGE_CHARS:],
        }
        participant_id = turn.get("participant_id")
        if participant_id:
            bounded_turn["participant_id"] = str(participant_id)
        bounded.append(bounded_turn)
    while bounded and sum(len(turn["user"]) + len(turn["assistant"]) for turn in bounded) > MAX_ROOM_CHARS:
        bounded.pop(0)
    return bounded


def _load_from_postgres(room_id: str) -> list[dict[str, Any]]:
    with connect_postgres() as connection:
        rows = connection.execute(
            """
            SELECT role::text, content, "userId"
            FROM "Message"
            WHERE "roomId" = %s
              AND message_type::text IN ('PROMPT', 'RAG')
            ORDER BY "createdAt" DESC, id DESC
            LIMIT %s
            """,
            (room_id, HYDRATION_MESSAGE_LIMIT),
        ).fetchall()

    turns: list[dict[str, Any]] = []
    pending_user: tuple[str, str | None] | None = None
    for role, content, participant_id in reversed(rows):
        if role == "USER":
            pending_user = (content, participant_id)
        elif role == "ASSISTANT" and pending_user is not None:
            turn: dict[str, Any] = {
                "user": pending_user[0],
                "assistant": content,
            }
            if pending_user[1]:
                turn["participant_id"] = str(pending_user[1])
            turns.append(turn)
            pending_user = None
    return _bounded_turns(turns)


async def get_recent_turns(room_id: str) -> list[dict[str, Any]]:
    with _cache_lock:
        cached = _cache.get(room_id)
        if cached is not None:
            _cache.move_to_end(room_id)
            return [turn.copy() for turn in cached]

    turns = await asyncio.to_thread(_load_from_postgres, room_id)
    with _cache_lock:
        cached = _cache.get(room_id)
        if cached is None:
            _cache[room_id] = turns
            _cache.move_to_end(room_id)
            while len(_cache) > MAX_CACHED_ROOMS:
                _cache.popitem(last=False)
            cached = turns
        return [turn.copy() for turn in cached]


async def refresh_recorded_turn(room_id: str, user: str, assistant: str) -> None:
    evict_room(room_id)
    turns = await get_recent_turns(room_id)
    if not turns:
        raise RuntimeError("Persisted conversation turn was not found during memory refresh")
    latest = turns[-1]
    if (
        latest["user"] != user[-MAX_MESSAGE_CHARS:]
        or latest["assistant"] != assistant[-MAX_MESSAGE_CHARS:]
    ):
        raise RuntimeError("Latest PostgreSQL conversation turn does not match the recorded turn")


def remember_turn(
    room_id: str,
    user: str,
    assistant: str,
    participant_id: str | None = None,
) -> None:
    turn: dict[str, Any] = {"user": user, "assistant": assistant}
    if participant_id:
        turn["participant_id"] = participant_id
    with _cache_lock:
        turns = _cache.get(room_id, [])
        turns.append(turn)
        _cache[room_id] = _bounded_turns(turns)
        _cache.move_to_end(room_id)
        while len(_cache) > MAX_CACHED_ROOMS:
            _cache.popitem(last=False)


def evict_room(room_id: str) -> None:
    with _cache_lock:
        _cache.pop(room_id, None)


def clear_all_cached_rooms() -> None:
    with _cache_lock:
        _cache.clear()
