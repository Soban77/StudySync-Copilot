from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from app.llm_usage import _event_payload, invoke_llm, normalize_usage, stream_llm, usage_scope


def test_provider_usage_metadata_is_normalized_and_cost_is_calculated_from_versioned_pricing():
    response = SimpleNamespace(
        usage_metadata={
            "input_tokens": 1_000_000,
            "output_tokens": 100_000,
            "input_token_details": {"cached_tokens": 100_000},
            "output_token_details": {"reasoning_tokens": 20_000},
        },
        response_metadata={},
    )
    assert normalize_usage(response) == {
        "input_tokens": 1_000_000,
        "output_tokens": 100_000,
        "cached_tokens": 100_000,
        "reasoning_tokens": 20_000,
    }
    context = SimpleNamespace(room_id="room-a", participant_id="user-a", turn_id="turn-a")
    payload = _event_payload(
        context=context,
        call_id="call-a",
        stage="answer",
        model="qwen/qwen3.8-27b",
        status="ok",
        prompt_text="unused",
        output_text="unused",
        usage=normalize_usage(response),
    )
    assert payload["pricing_version"] == "groq-2026-12-22-v1"
    assert str(payload["estimated_cost_usd"]) == "1.200000"
    assert payload["is_estimated"] is True
    assert payload["provider_cost_usd"] is None


def test_multi_stage_turn_persists_once_per_deterministic_call_id_and_rolls_up():
    saved: dict[str, dict] = {}

    def persist(event):
        saved.setdefault(event["call_id"], event)

    class FakeModel:
        model_name = "openai/gpt-oss-20b"

        async def ainvoke(self, prompt):
            return SimpleNamespace(
                content="short result",
                usage_metadata={"input_tokens": 100, "output_tokens": 10},
                response_metadata={},
            )

    async def run_turn():
        with patch("app.llm_usage.persist_usage_event", side_effect=persist):
            with usage_scope("room-a", "learner-a", "turn-a"):
                for stage in ("router", "query_rewriter", "quiz_gen", "repair"):
                    await invoke_llm(
                        FakeModel(),
                        "prompt",
                        stage=stage,
                        success_status="repair_retry" if stage == "repair" else "ok",
                    )
            # Simulate a reconnect replaying the same stage sequence for this turn.
            with usage_scope("room-a", "learner-a", "turn-a"):
                for stage in ("router", "query_rewriter", "quiz_gen", "repair"):
                    await invoke_llm(
                        FakeModel(),
                        "prompt",
                        stage=stage,
                        success_status="repair_retry" if stage == "repair" else "ok",
                    )

    asyncio.run(run_turn())
    assert len(saved) == 4
    assert {event["stage"] for event in saved.values()} == {
        "router", "query_rewriter", "quiz_gen", "repair",
    }
    assert sum(event["input_tokens"] for event in saved.values()) == 400
    assert sum(event["output_tokens"] for event in saved.values()) == 40
    assert {event["status"] for event in saved.values()} == {"ok", "repair_retry"}
    assert all(event["turn_id"] == "turn-a" and event["room_id"] == "room-a" for event in saved.values())


def test_absent_provider_usage_uses_character_estimate():
    payload = _event_payload(
        context=SimpleNamespace(room_id="room-a", participant_id=None, turn_id=None),
        call_id="call-estimated",
        stage="answer",
        model="unknown/model",
        status="ok",
        prompt_text="12345678",
        output_text="1234",
        usage=None,
    )
    assert payload["input_tokens"] == 2
    assert payload["output_tokens"] == 1
    assert payload["is_estimated"] is True


def test_stream_usage_is_persisted_in_finally_when_consumer_disconnects():
    saved: list[dict] = []

    class FakeChain:
        async def astream(self, _input):
            yield SimpleNamespace(content="first chunk", usage_metadata=None, response_metadata={})
            await asyncio.sleep(0)
            yield SimpleNamespace(content="second chunk", usage_metadata=None, response_metadata={})

    async def run():
        with patch("app.llm_usage.persist_usage_event", side_effect=lambda event: saved.append(event)):
            with usage_scope("room-stream", "learner", "turn-stream"):
                stream = stream_llm(FakeChain(), {"question": "short"}, stage="answer", model_name="openai/gpt-oss-120b")
                first = await anext(stream)
                assert first.content == "first chunk"
                await stream.aclose()

    asyncio.run(run())
    assert len(saved) == 1
    assert saved[0]["status"] == "aborted"
    assert saved[0]["output_tokens"] > 0
    assert saved[0]["turn_id"] == "turn-stream"
