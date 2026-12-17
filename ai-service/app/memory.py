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

_cache: OrderedDict[tuple[str, str | None], list[dict[str, Any]]] = OrderedDict()
_cache_lock = threading.RLock()


def _bounded_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    window_turn_count = min(MAX_TURNS_PER_ROOM, MAX_MESSAGES_PER_ROOM // 2)
    bounded: list[dict[str, Any]] = []
    for turn in turns[-window_turn_count:]:
        bounded_turn: dict[str, Any] = {
            "user": turn["user"][-MAX_MESSAGE_CHARS:],
            "assistant": turn["assistant"][-MAX_MESSAGE_CHARS:],
        }
        question_turn_id = turn.get("question_turn_id")
        if question_turn_id:
            bounded_turn["question_turn_id"] = str(question_turn_id)
        message_type = turn.get("message_type")
        if message_type:
            bounded_turn["message_type"] = str(message_type)
        participant_id = turn.get("participant_id")
        if participant_id:
            bounded_turn["participant_id"] = str(participant_id)
        bounded.append(bounded_turn)
    while bounded and sum(len(turn["user"]) + len(turn["assistant"]) for turn in bounded) > MAX_ROOM_CHARS:
        bounded.pop(0)
    return bounded


def _load_from_postgres(
    room_id: str,
    participant_id: str | None = None,
) -> list[dict[str, Any]]:
    participant_filter = 'AND "userId" = %s' if participant_id else ""
    parameters: tuple[Any, ...] = (
        (room_id, participant_id, HYDRATION_MESSAGE_LIMIT)
        if participant_id
        else (room_id, HYDRATION_MESSAGE_LIMIT)
    )
    with connect_postgres() as connection:
        rows = connection.execute(
            f"""
            SELECT role::text, content, "userId", "questionTurnId", message_type::text
            FROM "Message"
            WHERE "roomId" = %s
              AND message_type::text = 'RAG'
              {participant_filter}
            ORDER BY "createdAt" DESC, id DESC
            LIMIT %s
            """,
            parameters,
        ).fetchall()

    turns: list[dict[str, Any]] = []
    pending_users: dict[str, tuple[str, str | None]] = {}
    legacy_pending_user: tuple[str, str | None] | None = None
    for role, content, participant_id, question_turn_id, message_type in reversed(rows):
        if role == "USER":
            if question_turn_id:
                pending_users[str(question_turn_id)] = (content, participant_id)
            else:
                legacy_pending_user = (content, participant_id)
        elif role == "ASSISTANT" and question_turn_id and str(question_turn_id) in pending_users:
            user_content, user_id = pending_users.pop(str(question_turn_id))
            turn: dict[str, Any] = {
                "user": user_content,
                "assistant": content,
                "question_turn_id": str(question_turn_id),
                "message_type": message_type,
            }
            if user_id:
                turn["participant_id"] = str(user_id)
            turns.append(turn)
        elif role == "ASSISTANT" and not question_turn_id and legacy_pending_user is not None:
            turn = {
                "user": legacy_pending_user[0],
                "assistant": content,
                "message_type": message_type,
            }
            if legacy_pending_user[1]:
                turn["participant_id"] = str(legacy_pending_user[1])
            turns.append(turn)
            legacy_pending_user = None
    return _bounded_turns(turns)


async def get_recent_turns(
    room_id: str,
    participant_id: str | None = None,
) -> list[dict[str, Any]]:
    cache_key = (room_id, participant_id)
    with _cache_lock:
        cached = _cache.get(cache_key)
        if cached is not None:
            _cache.move_to_end(cache_key)
            return [turn.copy() for turn in cached]

    if participant_id is None:
        turns = await asyncio.to_thread(_load_from_postgres, room_id)
    else:
        turns = await asyncio.to_thread(
            _load_from_postgres,
            room_id,
            participant_id,
        )
    with _cache_lock:
        cached = _cache.get(cache_key)
        if cached is None:
            _cache[cache_key] = turns
            _cache.move_to_end(cache_key)
            while len(_cache) > MAX_CACHED_ROOMS:
                _cache.popitem(last=False)
            cached = turns
        return [turn.copy() for turn in cached]


async def refresh_recorded_turn(
    room_id: str,
    user: str,
    assistant: str,
    participant_id: str | None = None,
    question_turn_id: str | None = None,
) -> None:
    evict_room(room_id, participant_id)
    turns = await get_recent_turns(room_id, participant_id)
    if not turns:
        raise RuntimeError("Persisted conversation turn was not found during memory refresh")
    latest = turns[-1]
    if (
        latest["user"] != user[-MAX_MESSAGE_CHARS:]
        or latest["assistant"] != assistant[-MAX_MESSAGE_CHARS:]
        or (
            question_turn_id is not None
            and latest.get("question_turn_id") != question_turn_id
        )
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
    cache_key = (room_id, participant_id)
    with _cache_lock:
        turns = _cache.get(cache_key, [])
        turns.append(turn)
        _cache[cache_key] = _bounded_turns(turns)
        _cache.move_to_end(cache_key)
        while len(_cache) > MAX_CACHED_ROOMS:
            _cache.popitem(last=False)


def evict_room(room_id: str, participant_id: str | None = None) -> None:
    with _cache_lock:
        if participant_id is None:
            for key in [key for key in _cache if key[0] == room_id]:
                _cache.pop(key, None)
        else:
            _cache.pop((room_id, participant_id), None)


def clear_all_cached_rooms() -> None:
    with _cache_lock:
        _cache.clear()
