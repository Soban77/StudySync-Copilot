import asyncio
import json
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from app import main, qwen_explainer
from app.schemas import RecapSummaryRequest


class PendingCheckReadTests(unittest.TestCase):
    def test_read_is_scoped_to_room_and_participant_and_never_deletes(self):
        state = {
            "question_turn_id": "turn-a",
            "topic": "B-trees",
            "cross_question": "How does a split work?",
            "attempt_count": 1,
            "max_attempts": 3,
            "created_at": time.time() - 30,
        }

        class Connection:
            def __init__(self):
                self.statements = []

            def execute(self, query, parameters):
                self.statements.append((query, parameters))
                return MagicMock(fetchone=lambda: (json.dumps(state), time.time() + 300))

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        connection = Connection()
        with patch("app.postgres.connect_postgres", return_value=connection):
            result = qwen_explainer.read_active_pending_check_summary("room-a", "student-a")

        self.assertEqual(connection.statements[0][1], ("room-a", "student-a"))
        self.assertIn('"roomId" = %s AND "participantId" = %s', connection.statements[0][0])
        self.assertNotIn("DELETE", connection.statements[0][0].upper())
        self.assertEqual(result["question_turn_id"], "turn-a")
        self.assertEqual(result["attempt_count"], 1)
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(set(result), {
            "question_turn_id", "topic", "prompt", "attempt_count", "attempts", "created_at", "expires_at",
        })

    def test_expired_or_exhausted_rows_are_reported_as_absent_without_mutation(self):
        exhausted_state = {"question_turn_id": "turn-old", "attempt_count": 3, "max_attempts": 3}

        class Connection:
            def __init__(self, expires_at, state):
                self.expires_at = expires_at
                self.state = state
                self.query = ""

            def execute(self, query, _parameters):
                self.query = query
                return MagicMock(fetchone=lambda: (json.dumps(self.state), self.expires_at))

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        for expiry, state in [
            (time.time() - 5, {"attempt_count": 0, "max_attempts": 3}),
            (time.time() + 60, exhausted_state),
        ]:
            connection = Connection(expiry, state)
            with patch("app.postgres.connect_postgres", return_value=connection):
                self.assertIsNone(qwen_explainer.read_active_pending_check_summary("room-a", "student-a"))
            self.assertNotIn("DELETE", connection.query.upper())

    def test_endpoint_returns_empty_list_when_no_check_exists(self):
        with patch("app.qwen_explainer.read_active_pending_check_summary", return_value=None):
            result = asyncio.run(main.get_participant_pending_check("room-a", "student-a"))
        self.assertEqual(result, {"checks": []})


class RecapSummarizerTests(unittest.TestCase):
    def test_summary_call_uses_configured_small_token_budget_and_compacted_context(self):
        response = MagicMock(content="The room covered B-tree deletion from pages 14–16.")
        model = MagicMock()
        model.ainvoke.return_value = asyncio.sleep(0, result=response)
        with patch("langchain_groq.ChatGroq", return_value=model) as chat_groq:
            result = asyncio.run(main.summarize_recap(RecapSummaryRequest(
                topics_covered=["B-tree deletion: rotations restore balance."],
                sources=[{"filename": "trees.pdf", "page": 14}],
                suggested_next=["Review deletion cases"],
            )))
        kwargs = chat_groq.call_args.kwargs
        self.assertLessEqual(kwargs["max_tokens"], 350)
        self.assertGreater(kwargs["max_tokens"], 0)
        self.assertIn("B-tree deletion", model.ainvoke.call_args.args[0])
        self.assertEqual(result["summary"], response.content)

    def test_rate_limit_returns_http_429(self):
        class RateLimitError(Exception):
            status_code = 429

        model = MagicMock()
        model.ainvoke.side_effect = RateLimitError("limited")
        with patch("langchain_groq.ChatGroq", return_value=model):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(main.summarize_recap(RecapSummaryRequest()))
        self.assertEqual(raised.exception.status_code, 429)

    def test_provider_failure_returns_clear_service_error(self):
        model = MagicMock()
        model.ainvoke.side_effect = RuntimeError("provider down")
        with patch("langchain_groq.ChatGroq", return_value=model):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(main.summarize_recap(RecapSummaryRequest()))
        self.assertEqual(raised.exception.status_code, 503)

    def test_timeout_returns_gateway_timeout(self):
        model = MagicMock()
        with (
            patch("langchain_groq.ChatGroq", return_value=model),
            patch("app.main.asyncio.wait_for", side_effect=asyncio.TimeoutError),
        ):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(main.summarize_recap(RecapSummaryRequest()))
        self.assertEqual(raised.exception.status_code, 504)


if __name__ == "__main__":
    unittest.main()
