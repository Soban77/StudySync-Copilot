import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app import memory
from app.rag import _standalone_query


class ConversationMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        memory.clear_all_cached_rooms()

    def tearDown(self) -> None:
        memory.clear_all_cached_rooms()

    def test_cache_miss_hydrates_again_after_room_eviction(self) -> None:
        initial = [{"user": "first question", "assistant": "first answer"}]
        after_restart = [{"user": "persisted question", "assistant": "persisted answer"}]
        with patch("app.memory._load_from_postgres", return_value=initial) as load:
            self.assertEqual(asyncio.run(memory.get_recent_turns("room-a")), initial)
            self.assertEqual(asyncio.run(memory.get_recent_turns("room-a")), initial)
            load.assert_called_once_with("room-a")

        memory.evict_room("room-a")
        with patch("app.memory._load_from_postgres", return_value=after_restart) as load:
            self.assertEqual(asyncio.run(memory.get_recent_turns("room-a")), after_restart)
            load.assert_called_once_with("room-a")

    def test_memory_window_is_bounded_by_turns_and_characters(self) -> None:
        for index in range(memory.MAX_TURNS_PER_ROOM + 2):
            memory.remember_turn("room-b", f"question {index}", f"answer {index}")

        turns = asyncio.run(memory.get_recent_turns("room-b"))
        self.assertEqual(len(turns), memory.MAX_TURNS_PER_ROOM)
        self.assertEqual(turns[-1]["user"], "question 5")

        memory.remember_turn("room-b", "q" * 10_000, "a" * 10_000)
        turns = asyncio.run(memory.get_recent_turns("room-b"))
        self.assertLessEqual(len(turns), memory.MAX_TURNS_PER_ROOM)
        self.assertLessEqual(
            sum(len(turn["user"]) + len(turn["assistant"]) for turn in turns),
            memory.MAX_ROOM_CHARS,
        )
        self.assertTrue(all(
            len(message) <= memory.MAX_MESSAGE_CHARS
            for turn in turns
            for message in turn.values()
        ))

    def test_room_eviction_does_not_affect_other_rooms(self) -> None:
        memory.remember_turn("room-a", "question a", "answer a")
        memory.remember_turn("room-b", "question b", "answer b")

        memory.evict_room("room-a")

        with patch("app.memory._load_from_postgres", return_value=[]) as load:
            self.assertEqual(asyncio.run(memory.get_recent_turns("room-a")), [])
            load.assert_called_once_with("room-a")
        self.assertEqual(
            asyncio.run(memory.get_recent_turns("room-b")),
            [{"user": "question b", "assistant": "answer b"}],
        )

    def test_participant_memory_isolated_within_the_same_room(self) -> None:
        memory.remember_turn("shared-room", "a question", "a answer", "participant-a")
        memory.remember_turn("shared-room", "b question", "b answer", "participant-b")

        self.assertEqual(
            asyncio.run(memory.get_recent_turns("shared-room", "participant-a")),
            [{
                "user": "a question",
                "assistant": "a answer",
                "participant_id": "participant-a",
            }],
        )
        self.assertEqual(
            asyncio.run(memory.get_recent_turns("shared-room", "participant-b")),
            [{
                "user": "b question",
                "assistant": "b answer",
                "participant_id": "participant-b",
            }],
        )

    def test_recorded_turn_refreshes_the_cache_from_postgres(self) -> None:
        memory.remember_turn("room-c", "stale question", "stale answer")
        persisted = [{"user": "saved question", "assistant": "saved answer"}]
        with patch("app.memory._load_from_postgres", return_value=persisted) as load:
            asyncio.run(
                memory.refresh_recorded_turn(
                    "room-c", "saved question", "saved answer"
                )
            )
            load.assert_called_once_with("room-c")
        self.assertEqual(asyncio.run(memory.get_recent_turns("room-c")), persisted)

    def test_postgres_hydration_preserves_user_participant_id(self) -> None:
        class FakeConnection:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def execute(self, query, parameters):
                self.query = query
                self.parameters = parameters
                return self

            def fetchall(self):
                return [
                    ("ASSISTANT", "Grounded response", None, "turn-a", "RAG"),
                    ("USER", "Question from participant", "participant-a", "turn-a", "RAG"),
                ]

        connection = FakeConnection()
        with patch("app.memory.connect_postgres", return_value=connection):
            turns = memory._load_from_postgres("shared-room")

        self.assertEqual(
            turns,
            [{
                "user": "Question from participant",
                "assistant": "Grounded response",
                "question_turn_id": "turn-a",
                "message_type": "RAG",
                "participant_id": "participant-a",
            }],
        )
        self.assertIn('"userId"', connection.query)

    def test_scoped_hydration_excludes_quiz_review_messages_from_rag_history(self) -> None:
        class FakeConnection:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def execute(self, query, parameters):
                self.query = query
                self.parameters = parameters
                return self

            def fetchall(self):
                return [
                    ("ASSISTANT", "Grounded response", "participant-a", "turn-a", "RAG"),
                    ("USER", "Question from participant", "participant-a", "turn-a", "RAG"),
                ]

        connection = FakeConnection()
        with patch("app.memory.connect_postgres", return_value=connection):
            memory._load_from_postgres("shared-room", "participant-a")

        self.assertEqual(
            connection.parameters,
            ("shared-room", "participant-a", memory.HYDRATION_MESSAGE_LIMIT),
        )
        self.assertIn('AND "userId" = %s', connection.query)
        self.assertIn("message_type::text = 'RAG'", connection.query)
        self.assertNotIn("'QUIZ'", connection.query)

    def test_empty_primary_rewrite_retries_fallback_model(self) -> None:
        primary = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(
                content="  ",
                response_metadata={"finish_reason": "length"},
            ))
        )
        fallback = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(
                content="round robin quantum compared with I/O blocking",
                response_metadata={"finish_reason": "stop"},
            ))
        )
        with patch("langchain_groq.ChatGroq", side_effect=[primary, fallback]) as factory:
            with self.assertLogs("app.rag", level="WARNING") as log:
                query = asyncio.run(
                    _standalone_query(
                        "How does that differ?",
                        [{"user": "What is round robin?", "assistant": "It uses a time quantum."}],
                    )
                )

        self.assertIn("round robin quantum compared with I/O blocking", query)
        self.assertIn("Latest question: How does that differ?", query)
        self.assertIn("Prior subject: What is round robin?", query)
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(factory.call_args_list[0].kwargs["model"], "openai/gpt-oss-120b")
        self.assertEqual(factory.call_args_list[1].kwargs["model"], "openai/gpt-oss-20b")
        for call in factory.call_args_list:
            self.assertEqual(call.kwargs["reasoning_effort"], "low")
            self.assertEqual(call.kwargs["max_tokens"], 512)
            self.assertEqual(call.kwargs["temperature"], 0.0)
        self.assertIn("finish_reason=length", log.output[0])

    def test_followup_rewrite_preserves_latest_question_and_prior_subject(self) -> None:
        model = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(
                content="Round-robin quantum expiry compared with I/O blocking",
                response_metadata={"finish_reason": "stop"},
            ))
        )
        question = "How does that differ from waiting for I/O?"
        history = [{
            "user": "What happens when a round-robin process uses its whole time quantum?",
            "assistant": "The process returns to the ready queue after its quantum expires.",
        }]
        with patch("langchain_groq.ChatGroq", return_value=model):
            query = asyncio.run(_standalone_query(question, history))

        self.assertIn(question, query)
        self.assertIn("round-robin process uses its whole time quantum", query)
        self.assertIn("ready queue", query)

    def test_empty_or_failed_rewrites_use_context_preserving_query(self) -> None:
        primary = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(
                content="\x00",
                response_metadata={"finish_reason": "length"},
            ))
        )
        fallback = SimpleNamespace(
            ainvoke=AsyncMock(side_effect=RuntimeError("fallback unavailable"))
        )
        with patch("langchain_groq.ChatGroq", side_effect=[primary, fallback]):
            with self.assertLogs("app.rag", level="WARNING"):
                query = asyncio.run(
                    _standalone_query(
                        "How does that differ?",
                        [{"user": "What is round robin?", "assistant": "It uses a time quantum."}],
                    )
                )

        self.assertIn("What is round robin?", query)
        self.assertIn("How does that differ?", query)


if __name__ == "__main__":
    unittest.main()
