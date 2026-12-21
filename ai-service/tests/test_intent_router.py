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

    def test_confirmation_uses_front_door_schema_classifier(self) -> None:
        async def scenario() -> None:
            model = MagicMock()
            model.ainvoke = AsyncMock(return_value=SimpleNamespace(content='{"intent":"acknowledged_understood","confidence":0.99,"needs_clarification":false,"target_scope":"prior_turn"}'))
            fake_module = ModuleType("langchain_groq")
            fake_module.ChatGroq = MagicMock(return_value=model)
            with patch.dict(sys.modules, {"langchain_groq": fake_module}), patch(
                "app.intent_classifier.QWEN_API_KEY", "test-key"
            ), patch("app.intent_classifier._circuit_open_until", 0):
                result = await classify_message_intent_hybrid(
                    "okay understood",
                    has_active_check=True,
                )
            self.assertEqual(result, ("understood_confirmation", None))
            model.ainvoke.assert_awaited_once()

        asyncio.run(scenario())

    def test_classifier_is_primary_for_unrelated_topic_routing(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            route = IntentClassification(
                intent=Intent.new_query, confidence=0.99,
                needs_clarification=False, target_scope=TargetScope.room_doc,
                search_topic="oxygen",
            )
            with patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=route)) as classify:
                result = await classify_message_intent_hybrid("what is oxygen", has_active_check=True)
            self.assertEqual(result, ("new_topic_query", None))
            classify.assert_awaited_once()

        asyncio.run(scenario())

    def test_explicit_definition_uses_classifier_after_prior_hint_and_resolved_check(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            route = IntentClassification(
                intent=Intent.new_query, confidence=0.98,
                needs_clarification=False, target_scope=TargetScope.room_doc,
                search_topic="OpenMP reduction clause",
            )
            context = {"recent_turns": [{
                "type": "hint",
                "content": "reduction(+:sum) combines each thread's partial sum after the loop",
            }]}
            metadata = {}
            with patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=route)) as classify:
                result = await classify_message_intent_hybrid(
                    "what is reduction clause?",
                    has_active_check=False,
                    conversation_context=context,
                    route_metadata=metadata,
                )
            self.assertEqual(result, ("new_topic_query", None))
            classify.assert_awaited_once()
            self.assertEqual(metadata["search_topic"], "OpenMP reduction clause")

        asyncio.run(scenario())

    def test_intent_router_runs_only_when_classifier_unavailable(self) -> None:
        async def scenario() -> None:
            context = [{
                "role": "ASSISTANT", "messageType": "SUPPLEMENTARY_EXPLANATION",
                "content": "OpenMP reduction combines thread-local sums after the loop.",
            }]
            with patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=None)) as classify:
                result = await classify_message_intent_hybrid(
                    "explain in more detail", has_active_check=True,
                    recent_room_messages=context,
                )
            self.assertEqual(result, ("hint_request", None))
            classify.assert_awaited_once()

        asyncio.run(scenario())

    def test_ambiguous_active_check_message_uses_json_intent_classifier(self) -> None:
        async def scenario() -> None:
            model = MagicMock()
            model.ainvoke = AsyncMock(return_value=SimpleNamespace(
                content='{"intent":"acknowledged_understood","confidence":0.97,"needs_clarification":false,"target_scope":"prior_turn"}'
            ))
            factory = MagicMock(return_value=model)
            fake_module = ModuleType("langchain_groq")
            fake_module.ChatGroq = factory
            with patch.dict(sys.modules, {"langchain_groq": fake_module}), patch(
                "app.intent_classifier.QWEN_API_KEY", "test-key"
            ), patch("app.intent_classifier._circuit_open_until", 0):
                result = await classify_message_intent_hybrid(
                    "I think that is clear to me now",
                    has_active_check=True,
                )
            self.assertEqual(result, ("understood_confirmation", None))
            self.assertEqual(factory.call_args.kwargs["temperature"], 0.0)
            self.assertEqual(factory.call_args.kwargs["response_format"], {"type": "json_object"})

        asyncio.run(scenario())

    def test_front_door_classifier_returns_search_topic_for_retrieval(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            route = IntentClassification(
                intent=Intent.new_query, confidence=0.94, needs_clarification=False,
                target_scope=TargetScope.room_doc, search_topic="OpenMP reduction clause",
            )
            metadata = {}
            with patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=route)):
                result = await classify_message_intent_hybrid(
                    "How does OpenMP reduction combine thread sums?",
                    route_metadata=metadata,
                    conversation_context={"recent_turns": []},
                )
            self.assertEqual(result, ("new_topic_query", None))
            self.assertEqual(metadata["search_topic"], "OpenMP reduction clause")
            self.assertEqual(metadata["target_scope"], "room_doc")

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

    def test_whole_document_quiz_has_a_distinct_route_even_with_an_active_check(self) -> None:
        for message in (
            "generate a quiz for the whole PDF",
            "make a quiz from all room PDFs",
            "quiz the entire document",
        ):
            with self.subTest(message=message):
                self.assertEqual(
                    classify_message_intent(message, has_active_check=True),
                    ("generate_quiz", None),
                )

    def test_llm_document_quiz_route_and_scope_are_preserved(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, QuizScope, TargetScope

            route = IntentClassification(
                intent=Intent.generate_quiz, confidence=0.99,
                needs_clarification=False, target_scope=TargetScope.room_doc,
                scope=QuizScope.document, doc_id="doc-7",
            )
            metadata = {}
            with patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=route)):
                result = await classify_message_intent_hybrid(
                    "generate a quiz for the whole PDF", has_active_check=True,
                    route_metadata=metadata,
                )
            self.assertEqual(result, ("generate_quiz", None))
            self.assertEqual(metadata["quiz_scope"], "document")
            self.assertEqual(metadata["doc_id"], "doc-7")

        asyncio.run(scenario())

    def test_document_quiz_uses_deterministic_fallback_when_classifier_unavailable(self) -> None:
        async def scenario() -> None:
            metadata = {}
            with patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=None)):
                result = await classify_message_intent_hybrid(
                    "generate a quiz for the whole PDF", has_active_check=True,
                    route_metadata=metadata,
                )
            self.assertEqual(result, ("generate_quiz", None))
            self.assertEqual(metadata["quiz_scope"], "document")

        asyncio.run(scenario())

    def test_active_check_concession_keeps_precedence_over_document_quiz_cue(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            wrong_route = IntentClassification(
                intent=Intent.new_query, confidence=0.8,
                needs_clarification=False, target_scope=TargetScope.room_doc,
            )
            with patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=wrong_route)):
                result = await classify_message_intent_hybrid(
                    "I don't know, generate a quiz for the whole PDF",
                    has_active_check=True,
                )
            self.assertEqual(result, ("hint_request", None))

        asyncio.run(scenario())

    def test_social_ack_and_check_answer_are_distinct_from_new_topic(self) -> None:
        self.assertEqual(classify_message_intent("thanks")[0], "social_ack")
        self.assertEqual(classify_message_intent("It prevents races.", has_active_check=True)[0], "check_answer")
        self.assertEqual(classify_message_intent("dont know, how?", has_active_check=True)[0], "hint_request")
        self.assertEqual(classify_message_intent("what is oxygen")[0], "new_topic_query")

    def test_reveal_answer_requires_explicit_request_and_active_check(self) -> None:
        for message in (
            "don't know, what is the answer?",
            "just tell me",
            "give me the answer",
            "I give up",
        ):
            with self.subTest(message=message):
                self.assertEqual(classify_message_intent(message, has_active_check=True)[0], "reveal_answer")
                self.assertNotEqual(classify_message_intent(message, has_active_check=False)[0], "reveal_answer")

    def test_llm_reveal_route_is_blocked_without_owned_active_check(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            reveal = IntentClassification(
                intent=Intent.reveal_answer, confidence=0.99,
                needs_clarification=False, target_scope=TargetScope.prior_turn,
            )
            with patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=reveal)):
                routed = await classify_message_intent_hybrid(
                    "don't know, what is the answer?", has_active_check=False,
                    conversation_context={"recent_turns": []},
                )
            self.assertEqual(routed, ("clarification_request", None))

        asyncio.run(scenario())

    def test_explicit_active_check_reveal_cue_survives_classifier_misclassification(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            mistaken_concession = IntentClassification(
                intent=Intent.check_concession, confidence=0.99,
                needs_clarification=False, target_scope=TargetScope.prior_turn,
            )
            metadata = {}
            with patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=mistaken_concession)):
                routed = await classify_message_intent_hybrid(
                    "don't know, what is the answer?", has_active_check=True,
                    route_metadata=metadata,
                )
            self.assertEqual(routed, ("reveal_answer", None))
            self.assertEqual(metadata["policy_override"], "explicit_owner_reveal")

        asyncio.run(scenario())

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

