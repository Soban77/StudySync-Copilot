import asyncio
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import ValidationError

import app.intent_classifier as classifier
from app.intent_classifier import Intent, IntentClassification, TargetScope, build_router_context, classify_intent


class IntentClassifierTests(unittest.TestCase):
    def test_router_context_filters_noise_but_preserves_active_check_identity(self):
        context = build_router_context(
            [
                {"role": "USER", "content": "hi"},
                {"role": "ASSISTANT", "messageType": "CHAT", "content": "👍"},
                {"role": "USER", "content": "Explain reduction"},
                {"role": "ASSISTANT", "messageType": "SUPPLEMENTARY_EXPLANATION", "content": "Reduction combines partial sums."},
            ],
            pending_check={
                "question_turn_id": "turn-1", "cross_question": "Why local sums?",
                "explanation": "Threads use private partial sums.",
            },
        )
        self.assertEqual(context, {
            "recent_turns": [{
                "type": "supplementary_context",
                "content": "Reduction combines partial sums.",
            }],
        })

    def test_router_context_keeps_only_three_recent_safe_explanation_turns(self):
        context = build_router_context([
            {"role": "ASSISTANT", "messageType": "QUIZ_REVIEW", "content": "Quiz review: reduction was incorrect.", "createdAt": "2026-12-19T05:00:00Z"},
            {"role": "ASSISTANT", "messageType": "RAG", "content": "That topic appears unrelated to the uploaded PDFs and is out of context for this course room.", "createdAt": "2026-12-19T04:00:00Z"},
            {"role": "ASSISTANT", "messageType": "SUPPLEMENTARY_EXPLANATION", "metadata": {"stage": "hint_request"}, "content": "Hint: reduction gives each thread its own partial sum.", "createdAt": "2026-12-19T03:00:00Z"},
            {"role": "ASSISTANT", "messageType": "RAG", "content": "OpenMP uses compiler directives to parallelize loops.", "createdAt": "2026-12-19T02:00:00Z"},
            {"role": "ASSISTANT", "messageType": "SUPPLEMENTARY_EXPLANATION", "content": "Reduction combines thread-local sums at the end.", "createdAt": "2026-12-19T01:00:00Z"},
            {"role": "ASSISTANT", "messageType": "CHAT", "content": "Hello!", "createdAt": "2026-12-19T00:00:00Z"},
        ])
        self.assertEqual(context["recent_turns"], [
            {"type": "supplementary_context", "content": "Reduction combines thread-local sums at the end."},
            {"type": "rag_answer", "content": "OpenMP uses compiler directives to parallelize loops."},
            {"type": "hint", "content": "Hint: reduction gives each thread its own partial sum."},
        ])

    def test_closed_schema_rejects_unknown_values_and_extra_fields(self):
        with self.assertRaises(ValidationError):
            IntentClassification.model_validate({
                "intent": "quiz_request", "confidence": 0.9,
                "needs_clarification": False, "target_scope": "room_doc",
            })
        with self.assertRaises(ValidationError):
            IntentClassification.model_validate({
                "intent": "new_query", "confidence": 1.1,
                "needs_clarification": False, "target_scope": "none", "extra": 1,
            })

    def test_all_contract_intents_validate(self):
        for intent in Intent:
            with self.subTest(intent=intent):
                parsed = IntentClassification.model_validate_json(json.dumps({
                    "intent": intent.value, "confidence": 0.8,
                    "needs_clarification": False,
                    "target_scope": TargetScope.prior_turn.value,
                }))
                self.assertEqual(parsed.intent, intent)

    def test_scoped_classifier_input_and_single_shot_call(self):
        async def run():
            model = MagicMock()
            model.ainvoke = AsyncMock(return_value=SimpleNamespace(content=json.dumps({
                "intent": "request_extra_detail", "confidence": 0.97,
                "needs_clarification": False, "target_scope": "prior_turn",
            })))
            groq = ModuleType("langchain_groq")
            groq.ChatGroq = MagicMock(return_value=model)
            with patch.dict(sys.modules, {"langchain_groq": groq}), patch(
                "app.intent_classifier.QWEN_API_KEY", "test-key"
            ):
                classifier._circuit_open_until = 0
                result = await classify_intent(
                    user_message="explain that in detail", has_active_check=True,
                    active_check_question="Explain reduction", last_assistant_type="SUPPLEMENTARY_EXPLANATION",
                    domain_label="OpenMP",
                    conversation_context={
                        "recent_turns": [
                            {"type": "hint", "content": "reduction(+:sum) combines partial sums"},
                            {"type": "quiz_review", "content": "EXCLUDED quiz review text"},
                        ],
                        "pdf_chunks": ["EXCLUDED PDF chunk"],
                    },
                )
            self.assertEqual(result.intent, Intent.request_extra_detail)
            self.assertEqual(model.ainvoke.await_count, 1)
            prompt = model.ainvoke.await_args.args[0]
            self.assertIn('"active_check_question":"Explain reduction"', prompt)
            self.assertIn('"type":"hint"', prompt)
            self.assertIn("reduction(+:sum)", prompt)
            self.assertNotIn("EXCLUDED quiz review text", prompt)
            self.assertNotIn("EXCLUDED PDF chunk", prompt)
            self.assertNotIn('"domain_label"', prompt)
            self.assertNotIn('"last_assistant_type"', prompt)
            self.assertNotIn('"question_turn_id"', prompt)
            self.assertIn("Explicit definitional questions", prompt)

        asyncio.run(run())

    def test_malformed_json_falls_back_without_retry(self):
        async def run():
            model = MagicMock()
            model.ainvoke = AsyncMock(return_value=SimpleNamespace(content='{"intent":"answer"'))
            groq = ModuleType("langchain_groq")
            groq.ChatGroq = MagicMock(return_value=model)
            with patch.dict(sys.modules, {"langchain_groq": groq}), patch(
                "app.intent_classifier.QWEN_API_KEY", "test-key"
            ):
                classifier._circuit_open_until = 0
                result = await classify_intent(user_message="test", has_active_check=False)
            self.assertIsNone(result)
            self.assertEqual(model.ainvoke.await_count, 1)

        asyncio.run(run())

    def test_classifier_can_be_disabled_for_local_development_without_changing_default(self):
        async def run():
            with patch("app.intent_classifier.INTENT_CLASSIFIER_ENABLED", False):
                result = await classify_intent(user_message="hello", has_active_check=False)
            self.assertIsNone(result)
            self.assertEqual(classifier.classifier_status()["reason"], "disabled_by_configuration")

        asyncio.run(run())
