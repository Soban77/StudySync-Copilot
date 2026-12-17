import asyncio
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from app.intent_router import classify_message_intent, classify_message_intent_hybrid


class IntentRouterTests(unittest.TestCase):
    def test_understanding_confirmations_are_not_new_course_queries(self) -> None:
        for message in (
            "i have understood the concept",
            "got it",
            "okay understood",
            "okay, understood",
            "makes sense now",
        ):
            with self.subTest(message=message):
                self.assertEqual(classify_message_intent(message)[0], "understood_confirmation")

    def test_obvious_confirmation_uses_fast_path_without_llm(self) -> None:
        async def scenario() -> None:
            model = MagicMock()
            fake_module = ModuleType("langchain_groq")
            fake_module.ChatGroq = model
            with patch.dict(sys.modules, {"langchain_groq": fake_module}):
                result = await classify_message_intent_hybrid(
                    "okay understood",
                    has_active_check=True,
                )
            self.assertEqual(result, ("understood_confirmation", None))
            model.assert_not_called()

        asyncio.run(scenario())

    def test_clear_unrelated_topic_stays_on_rag_relevance_path(self) -> None:
        async def scenario() -> None:
            recent = [{
                "role": "USER",
                "messageType": "RAG",
                "content": "Explain mutex locking",
            }]
            model = MagicMock()
            fake_module = ModuleType("langchain_groq")
            fake_module.ChatGroq = model
            with patch.dict(sys.modules, {"langchain_groq": fake_module}):
                result = await classify_message_intent_hybrid(
                    "what is oxygen",
                    has_active_check=True,
                    recent_room_messages=recent,
                )
            self.assertEqual(result, ("new_topic_query", None))
            model.assert_not_called()

        asyncio.run(scenario())

    def test_ambiguous_active_check_message_uses_json_intent_classifier(self) -> None:
        async def scenario() -> None:
            model = MagicMock()
            model.ainvoke = AsyncMock(return_value=SimpleNamespace(
                content='{"intent":"understood_confirmation","quiz_question_count":null}'
            ))
            factory = MagicMock(return_value=model)
            fake_module = ModuleType("langchain_groq")
            fake_module.ChatGroq = factory
            with patch.dict(sys.modules, {"langchain_groq": fake_module}):
                result = await classify_message_intent_hybrid(
                    "I think that is clear to me now",
                    has_active_check=True,
                )
            self.assertEqual(result, ("understood_confirmation", None))
            self.assertEqual(factory.call_args.kwargs["temperature"], 0.0)
            self.assertEqual(factory.call_args.kwargs["response_format"], {"type": "json_object"})

        asyncio.run(scenario())

    def test_clarification_request_is_classified_before_rag(self) -> None:
        self.assertEqual(
            classify_message_intent("Can you explain it more simply?")[0],
            "clarification_request",
        )
        self.assertEqual(
            classify_message_intent("Could you give me an example?")[0],
            "clarification_request",
        )

    def test_quiz_request_extracts_one_to_three_question_counts(self) -> None:
        for count, message in ((1, "quiz me with 1 question"), (2, "give me a 2-question quiz"), (3, "make a quiz with three questions")):
            with self.subTest(count=count):
                self.assertEqual(classify_message_intent(message), ("quiz_request", count))

    def test_social_ack_and_check_answer_are_distinct_from_new_topic(self) -> None:
        self.assertEqual(classify_message_intent("thanks")[0], "social_ack")
        self.assertEqual(classify_message_intent("It prevents races.", has_active_check=True)[0], "check_answer")
        self.assertEqual(classify_message_intent("what is oxygen")[0], "new_topic_query")

    def test_unrelated_subject_inside_clarification_wording_is_still_a_new_topic(self) -> None:
        recent = [{
            "role": "USER",
            "messageType": "RAG",
            "content": "Explain mutex locking",
            "createdAt": "2026-12-15T10:00:00Z",
        }]
        self.assertEqual(
            classify_message_intent(
                "Can you explain oxygen more simply?",
                has_active_check=True,
                recent_room_messages=recent,
            )[0],
            "new_topic_query",
        )

