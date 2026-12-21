import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from app import qwen_explainer
from app import rag


class QwenExplainerTests(unittest.TestCase):
    def test_other_participant_message_does_not_touch_pending_check(self) -> None:
        qwen_explainer.store_pending_cross_question(
            "shared-room", "student-a", "Explain mutex locking",
            "A mutex protects shared state.", "How does a mutex prevent races?",
            "turn-a",
        )
        action, pending = qwen_explainer.route_pending_cross_question_message(
            "shared-room", "student-b", "What is virtual memory?",
        )
        self.assertEqual((action, pending), ("none", None))
        self.assertIn(("shared-room", "student-a"), qwen_explainer._PENDING_CROSS_QUESTIONS)

    def test_newer_peer_topic_supersedes_stale_check_without_retry(self) -> None:
        qwen_explainer.store_pending_cross_question(
            "shared-room", "student-a", "Explain mutex locking",
            "A mutex protects shared state.", "How does a mutex prevent races?",
            "turn-a",
        )
        pending = qwen_explainer._PENDING_CROSS_QUESTIONS[("shared-room", "student-a")]
        newer_messages = [{
            "userId": "student-b", "role": "USER", "messageType": "RAG",
            "content": "How does virtual memory paging work?",
            "createdAt": pending["created_at"] + 1,
        }]
        action, closed = qwen_explainer.route_pending_cross_question_message(
            "shared-room", "student-a", "Can you explain virtual memory paging?",
            newer_messages,
        )
        self.assertEqual(action, "superseded")
        self.assertEqual(closed["question_turn_id"], "turn-a")
        self.assertEqual(closed["attempt_count"], 0)
        self.assertNotIn(("shared-room", "student-a"), qwen_explainer._PENDING_CROSS_QUESTIONS)

    def test_missing_newer_room_messages_preserves_legacy_reply_routing(self) -> None:
        qwen_explainer.store_pending_cross_question(
            "shared-room", "student-a", "Explain mutex locking",
            "A mutex protects shared state.", "How does a mutex prevent races?",
        )
        action, _ = qwen_explainer.route_pending_cross_question_message(
            "shared-room", "student-a", "It prevents concurrent writes.",
        )
        self.assertEqual(action, "answer")

    def test_peer_answer_is_evaluated_without_mutating_owner_check_then_owner_can_complete(self) -> None:
        async def scenario() -> None:
            room_id = "peer-check-room"
            owner_id = "check-owner"
            peer_id = "helpful-peer"
            qwen_explainer.store_pending_cross_question(
                room_id,
                owner_id,
                "Explain mutex locking",
                "A mutex protects shared state and prevents races.",
                "How does a mutex prevent races?",
                "owner-question-turn",
            )
            qwen_explainer.store_pending_cross_question(
                room_id,
                peer_id,
                "Explain database transactions",
                "Transactions group database operations into one unit.",
                "What does atomicity guarantee?",
                "peer-question-turn",
            )
            check_key = (room_id, owner_id)
            peer_check_key = (room_id, peer_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[check_key])
            peer_before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[peer_check_key])
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)), \
                 patch.object(
                     qwen_explainer,
                     "evaluate_cross_question_reply",
                     new=AsyncMock(side_effect=[
                         {
                             "understanding_status": "partial_or_misconception",
                             "understanding_feedback": "The answer is partially correct.",
                             "accurate_points": ["It prevents races."],
                             "missing_or_unclear": ["It does so by controlling access."],
                         },
                         {
                             "understanding_status": "understood",
                             "understanding_feedback": "Correct: the mutex serializes access.",
                             "accurate_points": ["It serializes access."],
                             "missing_or_unclear": [],
                         },
                     ]),
                 ):
                peer_result = await qwen_explainer.handle_pending_cross_question_message(
                    room_id,
                    peer_id,
                    "It prevents races by ensuring only one thread accesses the shared state at a time.",
                )
                self.assertEqual(peer_result["action"], "peer_answer")
                self.assertEqual(peer_result["check_owner_id"], owner_id)
                self.assertEqual(peer_result["submitting_participant_id"], peer_id)
                self.assertEqual(peer_result["question_turn_id"], "owner-question-turn")
                self.assertEqual(peer_result["attempt_count"], 0)
                self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[check_key], before)
                self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[peer_check_key], peer_before)

                owner_result = await qwen_explainer.handle_pending_cross_question_message(
                    room_id,
                    owner_id,
                    "It prevents races by ensuring only one thread accesses shared state.",
                )
                self.assertEqual(owner_result["action"], "answer")
                self.assertEqual(owner_result["question_turn_id"], "owner-question-turn")
                self.assertEqual(owner_result["understanding_status"], "understood")
                self.assertTrue(owner_result["loop_closed"])
                self.assertNotIn(check_key, qwen_explainer._PENDING_CROSS_QUESTIONS)

        asyncio.run(scenario())

    def test_understood_confirmation_closes_only_the_owner_check_without_retry(self) -> None:
        async def scenario() -> None:
            room_id, participant_id = "confirmation-room", "confirmation-owner"
            qwen_explainer.store_pending_cross_question(
                room_id, participant_id, "Explain mutex locking",
                "A mutex serializes access.", "How does it prevent races?", "confirmation-turn",
            )
            key = (room_id, participant_id)
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)):
                result = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, participant_id, "i have understood the concept",
                )
            self.assertEqual(result["action"], "understood_confirmation")
            self.assertEqual(result["question_turn_id"], "confirmation-turn")
            self.assertEqual(result["attempt_count"], 0)
            self.assertTrue(result["loop_closed"])
            self.assertNotIn(key, qwen_explainer._PENDING_CROSS_QUESTIONS)

        asyncio.run(scenario())

    def test_owner_reveal_answers_active_check_and_closes_without_attempt_mutation(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            room_id, owner_id = "reveal-room", "owner-a"
            qwen_explainer.store_pending_cross_question(
                room_id, owner_id, "Explain OpenMP reduction",
                "OpenMP reduction combines each thread's private partial sum after the loop.",
                "Why does reduction combine private partial sums?", "reveal-turn",
            )
            key = (room_id, owner_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[key])
            result_route = IntentClassification(
                intent=Intent.reveal_answer, confidence=0.99,
                needs_clarification=False, target_scope=TargetScope.prior_turn,
            )
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)) as persist, \
                 patch.object(qwen_explainer, "reveal_pending_cross_question_answer", new=AsyncMock(
                     return_value="Each thread builds a private partial sum; the runtime combines them after the loop."
                 )) as reveal, \
                 patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=result_route)), \
                 patch.object(qwen_explainer, "evaluate_cross_question_reply", new=AsyncMock()) as grade:
                result = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, owner_id, "don't know, what is the answer?",
                )
            self.assertEqual(result["action"], "reveal_answer")
            self.assertEqual(result["intent"], "reveal_answer")
            self.assertEqual(result["status"], "revealed")
            self.assertTrue(result["loop_closed"])
            self.assertEqual(result["question_turn_id"], "reveal-turn")
            self.assertEqual(result["private_answer"], "Each thread builds a private partial sum; the runtime combines them after the loop.")
            self.assertEqual(result["attempt_count"], before["attempt_count"])
            self.assertNotIn(key, qwen_explainer._PENDING_CROSS_QUESTIONS)
            reveal.assert_awaited_once_with(before)
            grade.assert_not_awaited()
            persist.assert_awaited_once_with(room_id, owner_id)

        asyncio.run(scenario())

    def test_non_owner_cannot_reveal_another_participants_active_check(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            room_id, owner_id, peer_id = "reveal-peer-room", "participant-a", "participant-b"
            qwen_explainer.store_pending_cross_question(
                room_id, owner_id, "Explain OpenMP reduction",
                "Reduction combines thread-local partial sums.",
                "Why combine the partial sums?", "owner-reveal-turn",
            )
            owner_key = (room_id, owner_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[owner_key])
            classifier_reveal = IntentClassification(
                intent=Intent.reveal_answer, confidence=0.99,
                needs_clarification=False, target_scope=TargetScope.prior_turn,
            )
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=classifier_reveal)), \
                 patch.object(qwen_explainer, "reveal_pending_cross_question_answer", new=AsyncMock()) as reveal, \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock()) as persist:
                result = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, peer_id, "don't know, what is the answer?",
                )
            self.assertNotEqual(result["action"], "reveal_answer")
            self.assertIn(result["action"], {"standalone_clarification", "none"})
            self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[owner_key], before)
            reveal.assert_not_awaited()
            persist.assert_not_awaited()

        asyncio.run(scenario())

    def test_document_quiz_request_does_not_mutate_active_check(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, QuizScope, TargetScope

            room_id, participant_id = "document-quiz-room", "quiz-check-owner"
            qwen_explainer.store_pending_cross_question(
                room_id, participant_id, "Explain OpenMP reduction",
                "OpenMP combines private partial sums at the end of a reduction.",
                "Why does reduction avoid contention?", "quiz-owner-turn",
            )
            key = (room_id, participant_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[key])
            document_quiz = IntentClassification(
                intent=Intent.generate_quiz, confidence=0.99,
                needs_clarification=False, target_scope=TargetScope.room_doc,
                scope=QuizScope.document,
            )
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=document_quiz)), \
                 patch.object(qwen_explainer, "evaluate_cross_question_reply", new=AsyncMock()) as grade, \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock()) as persist:
                result = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, participant_id, "generate a quiz for the whole PDF",
                )
            self.assertEqual(result["action"], "none")
            self.assertEqual(result["intent"], "generate_quiz")
            self.assertEqual(result["quiz_scope"], "document")
            self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[key], before)
            grade.assert_not_awaited()
            persist.assert_not_awaited()

        asyncio.run(scenario())

    def test_okay_understood_resolves_active_check_and_keeps_question_turn(self) -> None:
        async def scenario() -> None:
            room_id, participant_id = "okay-confirmation-room", "confirmation-owner"
            qwen_explainer.store_pending_cross_question(
                room_id, participant_id, "Explain mutex locking",
                "A mutex serializes access.", "How does it prevent races?", "be771a88-turn",
            )
            key = (room_id, participant_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[key])
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)) as persist:
                result = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, participant_id, "okay understood",
                )
            self.assertEqual(result["action"], "understood_confirmation")
            self.assertEqual(result["question_turn_id"], "be771a88-turn")
            self.assertEqual(result["attempt_count"], before["attempt_count"])
            self.assertEqual(result["attempts_remaining"], 0)
            self.assertTrue(result["loop_closed"])
            self.assertEqual(result["quiz_question_count"], 3)
            self.assertNotIn(key, qwen_explainer._PENDING_CROSS_QUESTIONS)
            persist.assert_awaited_once_with(room_id, participant_id)

        asyncio.run(scenario())

    def test_clarification_request_keeps_owner_check_and_retry_count_unchanged(self) -> None:
        async def scenario() -> None:
            room_id, participant_id = "clarify-room", "clarify-owner"
            qwen_explainer.store_pending_cross_question(
                room_id, participant_id, "Explain mutex locking",
                "A mutex serializes access to shared state.", "How does a mutex prevent races?", "clarify-turn",
            )
            key = (room_id, participant_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[key])
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(
                     qwen_explainer,
                     "answer_cross_question_clarification",
                     new=AsyncMock(return_value="A mutex lets one thread enter at a time."),
                 ) as clarify:
                result = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, participant_id, "Can you explain it more simply?",
                )
            self.assertEqual(result["action"], "clarification")
            self.assertEqual(result["question_turn_id"], "clarify-turn")
            self.assertEqual(result["attempt_count"], 0)
            self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[key], before)
            clarify.assert_awaited_once()

        asyncio.run(scenario())

    def test_active_supplementary_check_detail_request_stays_on_prior_turn(self) -> None:
        async def scenario() -> None:
            room_id, participant_id = "openmp-detail-room", "openmp-detail-owner"
            qwen_explainer.store_pending_cross_question(
                room_id, participant_id, "Explain OpenMP reduction",
                "OpenMP reduction combines each thread's partial result after the loop.",
                "Why does reduction avoid conflicting updates?", "3791b4c6",
            )
            key = (room_id, participant_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[key])
            recent = [{
                "role": "ASSISTANT", "messageType": "SUPPLEMENTARY_EXPLANATION",
                "content": "OpenMP reduction combines thread-local partial sums after loop work.",
            }]
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(
                     qwen_explainer,
                     "answer_cross_question_clarification",
                     new=AsyncMock(return_value="OpenMP reduction creates private partial values, combines them after loop iterations, and avoids contention; for example, each thread sums its assigned range before a final combine."),
                 ) as explain, \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)), \
                 patch.object(rag, "_vector_store") as vector_store:
                events = [event async for event in rag.stream_answer(
                    room_id, "can you explain in detail?", participant_id=participant_id,
                    recent_room_messages=recent,
                )]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["type"], "cross-question-clarification")
            self.assertIn("OpenMP reduction creates private partial values", events[0]["private_answer"])
            self.assertIn("When you're ready, answer this check:", events[0]["restated_check"])
            self.assertEqual(events[0]["question_turn_id"], "3791b4c6")
            self.assertEqual(events[0]["attempt_count"], before["attempt_count"])
            self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[key], before)
            explain.assert_awaited_once()
            self.assertEqual(explain.await_args.kwargs["detail_level"], "detailed")
            self.assertEqual(explain.await_args.kwargs["prior_assistant_message"], recent[0]["content"])
            vector_store.assert_not_called()

        asyncio.run(scenario())

    def test_explain_in_more_detail_during_active_check_never_enters_rag(self) -> None:
        async def scenario() -> None:
            room_id, participant_id = "openmp-more-detail-room", "openmp-more-detail-owner"
            qwen_explainer.store_pending_cross_question(
                room_id, participant_id, "Explain OpenMP reduction",
                "Stored OpenMP explanation: each thread creates a partial sum; reduction combines them after the loop.",
                "Why does reduction avoid contention?", "00600d65",
            )
            key = (room_id, participant_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[key])
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(
                     qwen_explainer, "answer_cross_question_clarification",
                     new=AsyncMock(return_value="Each thread updates its private partial sum during the loop, then OpenMP combines the partial sums at the end. This avoids repeated contention on one shared total."),
                 ) as explain, \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)), \
                 patch.object(rag, "_vector_store") as vector_store:
                events = [event async for event in rag.stream_answer(
                    room_id, "explain in more detail?", participant_id=participant_id,
                    recent_room_messages=[{
                        "role": "ASSISTANT", "messageType": "SUPPLEMENTARY_EXPLANATION",
                        "content": "OpenMP reduction combines thread-local partial sums after the loop.",
                    }],
                )]
            self.assertEqual(events[0]["type"], "cross-question-clarification")
            self.assertIn("Why does reduction avoid contention?", events[0]["restated_check"])
            self.assertEqual(events[0]["question_turn_id"], "00600d65")
            self.assertEqual(events[0]["attempt_count"], before["attempt_count"])
            self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[key], before)
            self.assertEqual(explain.await_args.kwargs["detail_level"], "detailed")
            vector_store.assert_not_called()

        asyncio.run(scenario())

    def test_exact_active_check_elaboration_phrases_use_stored_openmp_context(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            phrases = (
                "can't understand, explain in detail?",
                "the above concept?",
            )
            for index, phrase in enumerate(phrases):
                room_id = f"openmp-exact-detail-room-{index}"
                participant_id = f"openmp-exact-detail-owner-{index}"
                question_turn_id = f"openmp-exact-detail-turn-{index}"
                explanation = (
                    "OpenMP reduction gives each thread a private partial sum. "
                    "After the loop, those partial sums are combined into the final result."
                )
                prior_reply = (
                    "Supplementary context\nOpenMP reduction combines thread-local partial sums "
                    "after the loop, which avoids contention on one shared total."
                )
                qwen_explainer.store_pending_cross_question(
                    room_id,
                    participant_id,
                    "Explain OpenMP reduction",
                    explanation,
                    "Why does reduction avoid contention?",
                    question_turn_id,
                )
                key = (room_id, participant_id)
                before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[key])
                classify = AsyncMock(return_value=IntentClassification(
                    intent=Intent.request_extra_detail,
                    confidence=0.99,
                    needs_clarification=False,
                    target_scope=TargetScope.prior_turn,
                ))
                recent = [{
                    "role": "ASSISTANT",
                    "messageType": "SUPPLEMENTARY_EXPLANATION",
                    "questionTurnId": question_turn_id,
                    "content": prior_reply,
                }]
                with patch("app.intent_classifier.classify_intent", new=classify), \
                     patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                     patch.object(
                         qwen_explainer,
                         "answer_cross_question_clarification",
                         new=AsyncMock(return_value=(
                             "OpenMP reduction keeps a private accumulator for each thread while the loop runs, "
                             "then combines those values at the end. If a shared total were updated every "
                             "iteration, threads could contend for that shared location."
                         )),
                     ) as explain, \
                     patch.object(qwen_explainer, "evaluate_cross_question_reply", new=AsyncMock()) as grade, \
                     patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)), \
                     patch.object(rag, "_vector_store") as vector_store:
                    events = [event async for event in rag.stream_answer(
                        room_id,
                        phrase,
                        participant_id=participant_id,
                        recent_room_messages=recent,
                    )]

                with self.subTest(phrase=phrase):
                    self.assertEqual(events[0]["type"], "cross-question-clarification")
                    self.assertNotEqual(events[0].get("action"), "standalone_clarification")
                    self.assertIn("OpenMP reduction", events[0]["private_answer"])
                    self.assertIn("Why does reduction avoid contention?", events[0]["restated_check"])
                    self.assertEqual(events[0]["question_turn_id"], question_turn_id)
                    self.assertEqual(events[0]["attempt_count"], before["attempt_count"])
                    self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[key], before)
                    self.assertEqual(explain.await_args.args[0]["explanation"], explanation)
                    self.assertEqual(explain.await_args.kwargs["prior_assistant_message"], prior_reply)
                    self.assertEqual(explain.await_args.kwargs["detail_level"], "detailed")
                    grade.assert_not_awaited()
                    vector_store.assert_not_called()

        asyncio.run(scenario())

    def test_prior_explanation_without_pending_check_is_not_standalone_clarification(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            recent = [{
                "role": "ASSISTANT",
                "messageType": "SUPPLEMENTARY_EXPLANATION",
                "questionTurnId": "prior-openmp-turn",
                "content": (
                    "Supplementary context\nOpenMP reduction gives each thread a private partial sum "
                    "and combines the sums after the loop."
                ),
            }]
            classify = AsyncMock(return_value=IntentClassification(
                intent=Intent.request_extra_detail,
                confidence=0.97,
                needs_clarification=False,
                target_scope=TargetScope.prior_turn,
            ))
            with patch("app.intent_classifier.classify_intent", new=classify), \
                 patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(
                     qwen_explainer,
                     "answer_cross_question_clarification",
                     new=AsyncMock(return_value="OpenMP reduction combines the thread-local partial sums after the loop."),
                 ) as explain, \
                 patch.object(rag, "_vector_store") as vector_store:
                result = await qwen_explainer.handle_pending_cross_question_message(
                    "prior-openmp-room",
                    "prior-openmp-owner",
                    "the above concept?",
                    recent,
                )

            self.assertEqual(result["action"], "clarification")
            self.assertNotEqual(result["action"], "standalone_clarification")
            self.assertIn("OpenMP reduction", result["private_answer"])
            self.assertEqual(result["question_turn_id"], "prior-openmp-turn")
            self.assertEqual(explain.await_args.args[0]["explanation"], recent[0]["content"].split("\n", 1)[1])
            self.assertEqual(explain.await_args.kwargs["detail_level"], "detailed")
            vector_store.assert_not_called()

        asyncio.run(scenario())

    def test_multiturn_openmp_hint_confirmation_quiz_review_then_definition_is_new_query(self) -> None:
        async def scenario() -> None:
            from app.intent_classifier import Intent, IntentClassification, TargetScope

            room_id, participant_id = "openmp-sequence-room", "openmp-sequence-owner"
            recent: list[dict[str, object]] = []
            routes = [
                IntentClassification(
                    intent=Intent.new_query, confidence=0.99,
                    needs_clarification=False, target_scope=TargetScope.room_doc,
                    search_topic="OpenMP definition",
                ),
                IntentClassification(
                    intent=Intent.request_extra_detail, confidence=0.98,
                    needs_clarification=False, target_scope=TargetScope.prior_turn,
                ),
                IntentClassification(
                    intent=Intent.acknowledged_understood, confidence=0.99,
                    needs_clarification=False, target_scope=TargetScope.prior_turn,
                ),
                IntentClassification(
                    intent=Intent.new_query, confidence=0.99,
                    needs_clarification=False, target_scope=TargetScope.room_doc,
                    search_topic="OpenMP reduction clause",
                ),
            ]
            explanation = (
                "OpenMP reduction applies reduction(+:sum) so each thread accumulates a private partial sum. "
                "The partial sums are combined after the loop."
            )
            assistant_hint = {
                "role": "ASSISTANT",
                "messageType": "SUPPLEMENTARY_EXPLANATION",
                "metadata": {"stage": "supplementary_explanation", "sourceStatus": "supplementary_only"},
                "content": explanation,
                "createdAt": "2026-12-19T10:02:00Z",
                "questionTurnId": "openmp-sequence-turn",
            }
            classifier = AsyncMock(side_effect=routes)
            with patch("app.intent_classifier.classify_intent", new=classifier), \
                 patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)), \
                 patch.object(qwen_explainer, "_evaluate_peer_pending_check", new=AsyncMock(return_value={"action": "none"})), \
                 patch.object(
                     qwen_explainer,
                     "answer_cross_question_clarification",
                     new=AsyncMock(return_value="Each thread updates a private sum using reduction(+:sum), then OpenMP combines the partial sums after the loop."),
                 ) as explain, \
                 patch.object(qwen_explainer, "evaluate_cross_question_reply", new=AsyncMock()) as grade:
                first = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, participant_id, "what is openMP?", recent,
                )
                self.assertEqual(first["intent"], "new_topic_query")
                recent = [{
                    "role": "ASSISTANT", "messageType": "RAG",
                    "content": "OpenMP adds compiler directives for shared-memory parallelism.",
                    "createdAt": "2026-12-19T10:00:00Z",
                }]
                qwen_explainer.store_pending_cross_question(
                    room_id, participant_id, "what is openMP?", explanation,
                    "Why does reduction(+:sum) avoid contention?", "openmp-sequence-turn",
                )
                recent.insert(0, assistant_hint)

                before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[(room_id, participant_id)])
                hint = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, participant_id, "explain in more detail", recent,
                )
                self.assertEqual(hint["action"], "hint_request")
                self.assertIn("reduction(+:sum)", hint["private_answer"])
                self.assertEqual(hint["attempt_count"], before["attempt_count"])
                self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[(room_id, participant_id)], before)
                recent.insert(0, {
                    "role": "ASSISTANT", "messageType": "SUPPLEMENTARY_EXPLANATION",
                    "metadata": {"stage": "hint_request"},
                    "content": "Hint: reduction(+:sum) combines thread-local partial sums after the loop.",
                    "createdAt": "2026-12-19T10:03:00Z",
                    "questionTurnId": "openmp-sequence-turn",
                })

                confirmed = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, participant_id, "got it understood", recent,
                )
                self.assertEqual(confirmed["action"], "understood_confirmation")
                self.assertNotIn((room_id, participant_id), qwen_explainer._PENDING_CROSS_QUESTIONS)
                recent.insert(0, {
                    "role": "ASSISTANT", "messageType": "QUIZ_REVIEW",
                    "content": "Quiz review summary: reduction definition was incorrect. Quiz review red herring.",
                    "createdAt": "2026-12-19T10:05:00Z",
                })
                recent.insert(0, {
                    "role": "ASSISTANT", "messageType": "RAG",
                    "metadata": {"sourceStatus": "out_of_context"},
                    "content": "That topic appears unrelated to the uploaded PDFs and is out of context for this course room.",
                    "createdAt": "2026-12-19T10:06:00Z",
                })
                final = await qwen_explainer.handle_pending_cross_question_message(
                    room_id, participant_id, "what is reduction clause?", recent,
                )

            self.assertEqual(final["intent"], "new_topic_query")
            self.assertEqual(final["search_topic"], "OpenMP reduction clause")
            self.assertNotIn("Clarification provided.", str(final))
            self.assertNotIn("appears unrelated to the uploaded PDFs", str(final))
            sent_context = classifier.await_args_list[-1].kwargs["conversation_context"]["recent_turns"]
            self.assertEqual([turn["type"] for turn in sent_context], ["rag_answer", "supplementary_context", "hint"])
            self.assertNotIn("Quiz review", str(sent_context))
            self.assertNotIn("out of context", str(sent_context))
            self.assertEqual(explain.await_args.kwargs["detail_level"], "detailed")
            grade.assert_not_awaited()

        asyncio.run(scenario())

    def test_standalone_confusion_asks_for_topic_without_vector_search(self) -> None:
        async def scenario() -> None:
            with patch.object(rag, "_vector_store") as vector_store:
                events = [event async for event in rag.stream_answer(
                    "standalone-confusion-room", "can't understand", participant_id="student-x",
                )]
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["type"], "token")
            self.assertIn("What part would you like me to explain?", events[0]["text"])
            vector_store.assert_not_called()

        asyncio.run(scenario())

    def test_active_check_concession_followup_uses_saved_context_without_retry(self) -> None:
        async def scenario() -> None:
            room_id, participant_id = "openmp-concession-room", "openmp-concession-owner"
            qwen_explainer.store_pending_cross_question(
                room_id, participant_id, "Explain OpenMP reduction",
                "OpenMP reduction combines per-thread partial sums after the loop.",
                "Why are private partial sums useful?", "b1b7ffaf",
            )
            key = (room_id, participant_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[key])
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(
                     qwen_explainer, "answer_cross_question_clarification",
                     new=AsyncMock(return_value="Each thread accumulates locally, then OpenMP combines the partial sums; this reduces contention."),
                 ) as explain, \
                 patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)), \
                 patch.object(rag, "_vector_store") as vector_store:
                events = [event async for event in rag.stream_answer(
                    room_id, "dont know , how?", participant_id=participant_id,
                )]
            self.assertEqual(events[0]["type"], "cross-question-clarification")
            self.assertIn("OpenMP combines the partial sums", events[0]["private_answer"])
            self.assertEqual(events[0]["question_turn_id"], "b1b7ffaf")
            self.assertEqual(events[0]["attempt_count"], 0)
            self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[key], before)
            self.assertEqual(explain.await_args.args[0]["explanation"], before["explanation"])
            vector_store.assert_not_called()

        asyncio.run(scenario())

    def test_active_check_give_answer_how_is_guidance_not_rag_or_grading(self) -> None:
        async def scenario() -> None:
            room_id, participant_id = "answer-how-room", "answer-how-owner"
            qwen_explainer.store_pending_cross_question(
                room_id, participant_id, "Explain OpenMP reduction",
                "OpenMP combines each thread's partial sum after loop iterations.",
                "Why are local sums useful?", "answer-how-turn",
            )
            key = (room_id, participant_id)
            before = dict(qwen_explainer._PENDING_CROSS_QUESTIONS[key])
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                 patch.object(
                     qwen_explainer, "answer_cross_question_clarification",
                     new=AsyncMock(return_value="Think of each thread keeping a private subtotal; combining subtotals afterward reduces contention."),
                 ) as explain, \
                 patch.object(qwen_explainer, "evaluate_cross_question_reply", new=AsyncMock()) as grade, \
                 patch.object(rag, "_vector_store") as vector_store:
                events = [event async for event in rag.stream_answer(
                    room_id, "give answer how?", participant_id=participant_id,
                )]
            self.assertEqual(events[0]["type"], "cross-question-clarification")
            self.assertIn("private subtotal", events[0]["private_answer"])
            self.assertEqual(events[0]["question_turn_id"], "answer-how-turn")
            self.assertEqual(events[0]["attempt_count"], before["attempt_count"])
            self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[key], before)
            explain.assert_awaited_once()
            grade.assert_not_awaited()
            vector_store.assert_not_called()

        asyncio.run(scenario())

    def test_understanding_prompt_explicitly_accepts_minor_spelling_errors(self) -> None:
        prompt = qwen_explainer._understanding_prompt(
            {
                "cross_question": "What does pthread synchronization protect?",
                "course_context": "The course notes say a mutex serializes access to shared state.",
            },
            "sinchronisation prevents concurrent writes",
        )
        self.assertIn("ignore spelling mistakes", prompt.lower())
        self.assertIn("minor typos", prompt.lower())
        self.assertIn("technical term is misspelled", prompt.lower())
        self.assertIn("PDF-grounded course answer", prompt)
        self.assertIn("course notes say a mutex serializes", prompt)

    def test_plain_markdown_math_is_cleaned_for_supplementary_context(self) -> None:
        self.assertEqual(
            qwen_explainer._clean_math_markup(r"$O_2$ and $H_{2}O$; \(x^2\)"),
            "O₂ and H₂O; x²",
        )

    def test_pending_check_persistence_serializes_sets_and_restores_them(self) -> None:
        connection = MagicMock()
        connection.__enter__.return_value = connection
        state = {
            "topic": "OpenMP",
            "topic_tokens": {"threads", "openmp", "parallel"},
            "seen_questions": {"question-b", "question-a"},
            "expires_at": 9999999999.0,
        }
        with patch("app.postgres.connect_postgres", return_value=connection):
            qwen_explainer._save_pending_check_record(
                "room-json-state",
                "student-json-state",
                state,
            )

        serialized = connection.execute.call_args.args[1][2]
        saved = json.loads(serialized)
        self.assertEqual(saved["topic_tokens"], ["openmp", "parallel", "threads"])
        self.assertEqual(saved["seen_questions"], ["question-a", "question-b"])

        connection.execute.return_value.fetchone.return_value = (
            json.dumps(saved),
            state["expires_at"],
        )
        with patch("app.postgres.connect_postgres", return_value=connection):
            with self.assertLogs("app.qwen_explainer", level="INFO") as lookup_logs:
                loaded = qwen_explainer._load_pending_check_record(
                    "room-json-state",
                    "student-json-state",
                )

        self.assertIsNotNone(loaded)
        self.assertTrue(any(
            "postgres_row_found=true status=active attempt_count=0" in line
            for line in lookup_logs.output
        ))
        assert loaded is not None
        self.assertEqual(loaded["topic_tokens"], state["topic_tokens"])
        self.assertEqual(loaded["seen_questions"], state["seen_questions"])

    def test_pending_check_persistence_failure_suppresses_question_without_failing_explanation(self) -> None:
        room_id = "room-persist-failure"
        participant_id = "student-persist-failure"
        with (
            patch("app.qwen_explainer._PENDING_CHECK_STORE_READY", True),
            patch(
                "app.qwen_explainer.generate_explanation",
                new=AsyncMock(return_value="OpenMP distributes work across threads."),
            ),
            patch(
                "app.qwen_explainer.generate_cross_question",
                new=AsyncMock(return_value="How does OpenMP distribute work?"),
            ),
            patch(
                "app.qwen_explainer._persist_pending_check_state",
                new=AsyncMock(return_value=False),
            ),
        ):
            result = asyncio.run(
                qwen_explainer.explain_if_needed(
                    "Explain OpenMP beyond the PDF.",
                    "The slides mention OpenMP.",
                    [],
                    force_explain=True,
                    room_id=room_id,
                    participant_id=participant_id,
                )
            )

        self.assertEqual(
            result["beyond_pdf_explanation"],
            "OpenMP distributes work across threads.",
        )
        self.assertIsNone(result["cross_question"])
        self.assertIn("could not be saved", result["pending_check_error"])
        self.assertNotIn((room_id, participant_id), qwen_explainer._PENDING_CROSS_QUESTIONS)

    def test_pending_check_claim_persistence_failure_does_not_evaluate_reply(self) -> None:
        room_id = "room-claim-failure"
        participant_id = "student-claim-failure"
        key = (room_id, participant_id)
        pending = {
            "topic": "OpenMP",
            "topic_tokens": {"openmp", "threads"},
            "cross_question": "How does OpenMP distribute work?",
            "attempt_count": 0,
            "max_attempts": 3,
            "evaluation_in_progress": False,
        }
        qwen_explainer._PENDING_CROSS_QUESTIONS[key] = pending.copy()

        with (
            patch(
                "app.qwen_explainer._hydrate_pending_check_state",
                new=AsyncMock(),
            ),
            patch(
                "app.qwen_explainer.route_pending_cross_question_message",
                return_value=("answer", pending.copy()),
            ),
            patch(
                "app.qwen_explainer._persist_pending_check_state",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "app.qwen_explainer.evaluate_cross_question_reply",
                new=AsyncMock(),
            ) as evaluate,
        ):
            result = asyncio.run(
                qwen_explainer.handle_pending_cross_question_message(
                    room_id,
                    participant_id,
                    "OpenMP uses threads.",
                )
            )

        self.assertEqual(result["action"], "persistence_error")
        evaluate.assert_not_awaited()
        self.assertEqual(qwen_explainer._PENDING_CROSS_QUESTIONS[key], pending)
        qwen_explainer._PENDING_CROSS_QUESTIONS.pop(key, None)

    def test_simple_lookup_skips_model_call(self) -> None:
        with patch(
            "app.qwen_explainer.generate_explanation",
            new=AsyncMock(),
        ) as generate:
            result = asyncio.run(
                qwen_explainer.explain_if_needed(
                    "What is a mutex?",
                    "A mutex is a lock that protects a critical section.",
                    [],
                )
            )

        self.assertIsNone(result["beyond_pdf_explanation"])
        self.assertFalse(result["explanation_triggered"])
        self.assertIsNone(result["trigger_reason"])
        generate.assert_not_awaited()

    def test_abstention_skips_unless_explicitly_requested(self) -> None:
        for answer in (
            "I couldn't find relevant information in the uploaded course materials.",
            "I couldn't find any uploaded course materials for this room.",
            "The retrieved materials do not support that answer.",
            "There is no supporting PDF evidence for this question.",
        ):
            with self.subTest(answer=answer):
                should_explain, reason = qwen_explainer.analyze_difficulty(
                    "Why does a mutex prevent races?",
                    answer,
                    [],
                    has_retrieved_context=False,
                )
                self.assertFalse(should_explain)
                self.assertIsNone(reason)

        answer = "I couldn't find relevant information in the uploaded course materials."
        with patch(
            "app.qwen_explainer.generate_explanation",
            new=AsyncMock(return_value="General explanation, not PDF evidence."),
        ) as generate:
            result = asyncio.run(
                qwen_explainer.explain_if_needed(
                    "Why does a mutex prevent races?",
                    answer,
                    [],
                    force_explain=True,
                )
            )
        self.assertTrue(result["explanation_triggered"])
        self.assertEqual(result["trigger_reason"], "explicit_request")
        self.assertEqual(
            result["beyond_pdf_explanation"],
            "General explanation, not PDF evidence.",
        )
        generate.assert_awaited_once()

    def test_confusion_and_conceptual_query_triggers_explanation(self) -> None:
        for query in (
            "I don't understand how a mutex protects a critical section.",
            "What's the intuition behind virtual memory?",
            "How does a TLB miss work?",
            "What is the difference between buffering and caching?",
        ):
            with self.subTest(query=query):
                should_explain, reason = qwen_explainer.analyze_difficulty(
                    query,
                    "The notes define the requested concept.",
                    [],
                )
                self.assertTrue(should_explain)
                self.assertEqual(reason, "explicit_confusion_or_detail")

    def test_same_topic_followups_from_distinct_participants_trigger(self) -> None:
        history = [
            {
                "user": "How does a mutex protect the bounded buffer?",
                "assistant": "It protects modifications to the shared buffer.",
                "participant_id": "student-a",
            },
        ]
        should_explain, reason = qwen_explainer.analyze_difficulty(
            "Mutex and bounded buffer",
            "A mutex protects modifications to the shared buffer.",
            history,
            participant_id="student-b",
        )
        self.assertTrue(should_explain)
        self.assertEqual(reason, "multi_participant_followup")

    def test_multiple_same_topic_clarifications_also_trigger(self) -> None:
        history = [
            {
                "user": "Why does a mutex protect the bounded buffer?",
                "assistant": "It serializes changes to shared state.",
            },
            {
                "user": "Can you explain why the mutex is needed in the buffer?",
                "assistant": "It prevents concurrent updates.",
            },
        ]
        should_explain, reason = qwen_explainer.analyze_difficulty(
            "Mutex and bounded buffer",
            "A mutex protects shared buffer updates.",
            history,
        )
        self.assertTrue(should_explain)
        self.assertEqual(reason, "multi_participant_followup")

    def test_explanation_uses_groq_key_and_hides_reasoning(self) -> None:
        response = SimpleNamespace(
            content="<think>private reasoning</think><|final|>Clear supplementary explanation."
        )
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=response))
        with (
            patch("app.qwen_explainer.QWEN_API_KEY", "shared-groq-key"),
            patch("app.qwen_explainer.QWEN_BASE_URL", None),
            patch("app.qwen_explainer.QWEN_EXPLAINER_MODEL", "qwen/qwen3.8-27b"),
            patch("app.qwen_explainer.QWEN_EXPLAINER_TIMEOUT_SECONDS", "12"),
            patch("app.qwen_explainer.QWEN_EXPLAINER_MAX_TOKENS", "1400"),
            patch("langchain_groq.ChatGroq", return_value=model) as factory,
        ):
            explanation = asyncio.run(
                qwen_explainer.generate_explanation(
                    "Why does a mutex prevent a race?",
                    "The PDF says a mutex protects shared state [notes, p. 3].",
                    [{"user": "What is a mutex?", "assistant": "It is a lock."}],
                )
            )

        self.assertEqual(explanation, "Clear supplementary explanation.")
        factory.assert_called_once()
        self.assertEqual(factory.call_args.kwargs["model"], "qwen/qwen3.8-27b")
        self.assertEqual(factory.call_args.kwargs["groq_api_key"], "shared-groq-key")
        self.assertIsNone(factory.call_args.kwargs["base_url"])
        self.assertEqual(factory.call_args.kwargs["timeout"], 12.0)
        self.assertEqual(factory.call_args.kwargs["max_tokens"], 1400)
        self.assertNotIn("reasoning_format", factory.call_args.kwargs)
        prompt = model.ainvoke.await_args.args[0]
        self.assertIn("supplementary explanation beyond the uploaded PDF", prompt)
        self.assertIn("Do not invent PDF evidence", prompt)
        self.assertIn("finish with a complete sentence", prompt)
        self.assertIn("exactly 2-3 sentences", prompt)
        self.assertIn("exactly one short, concrete example", prompt)
        self.assertIn("'Example:'", prompt)
        self.assertNotIn("250", prompt)
        self.assertNotIn("participant_id", prompt)

    def test_supplementary_prompt_requires_concise_takeaway_then_single_example(self) -> None:
        prompt = qwen_explainer._prompt(
            "Explain why a mutex prevents races.",
            "A mutex protects shared state [lecture.pdf, p. 3].",
            [],
        )
        self.assertIn("exactly 2-3 sentences", prompt)
        self.assertIn("direct plain-language takeaway", prompt)
        self.assertIn("exactly one short, concrete example", prompt)
        self.assertIn("Do not add extra points, multiple examples", prompt)

    def test_length_terminated_explanation_uses_complete_fallback(self) -> None:
        primary = SimpleNamespace(
            content="The explanation ends mid-sentence because",
            response_metadata={
                "finish_reason": "length",
                "token_usage": {"completion_tokens": 1400},
            },
        )
        fallback = SimpleNamespace(
            content="The complete explanation ends with a full sentence.",
            response_metadata={
                "finish_reason": "stop",
                "token_usage": {"completion_tokens": 12},
            },
        )
        model = SimpleNamespace(ainvoke=AsyncMock(side_effect=[primary, fallback]))
        with (
            patch("app.qwen_explainer.QWEN_EXPLAINER_MAX_TOKENS", "1400"),
            patch(
                "app.qwen_explainer.QWEN_EXPLAINER_FALLBACK_MODEL",
                "openai/gpt-oss-20b",
            ),
            patch("langchain_groq.ChatGroq", return_value=model) as factory,
            self.assertLogs("app.qwen_explainer", level="WARNING") as logs,
        ):
            explanation = asyncio.run(
                qwen_explainer.generate_explanation(
                    "Explain OpenMP parallel loops.",
                    "The PDF mentions OpenMP.",
                    [],
                )
            )

        self.assertEqual(
            explanation,
            "The complete explanation ends with a full sentence.",
        )
        self.assertEqual(factory.call_count, 2)
        self.assertTrue(all(
            call.kwargs["max_tokens"] == 1400
            for call in factory.call_args_list
        ))
        self.assertTrue(all(
            "exactly 2-3 sentences" in call.args[0]
            and "exactly one short, concrete example" in call.args[0]
            for call in model.ainvoke.await_args_list
        ))
        self.assertTrue(any("finish_reason=length" in message for message in logs.output))
        self.assertTrue(any("output_chars=" in message for message in logs.output))

    def test_near_limit_completion_logs_token_and_character_lengths(self) -> None:
        response = SimpleNamespace(
            content="A complete supplementary explanation.",
            response_metadata={
                "finish_reason": "stop",
                "token_usage": {"completion_tokens": 1300},
            },
        )
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=response))
        with (
            patch("app.qwen_explainer.QWEN_EXPLAINER_MAX_TOKENS", "1400"),
            patch("langchain_groq.ChatGroq", return_value=model),
            self.assertLogs("app.qwen_explainer", level="WARNING") as logs,
        ):
            explanation = asyncio.run(
                qwen_explainer.generate_explanation(
                    "Explain OpenMP.",
                    "The PDF mentions OpenMP.",
                    [],
                )
            )

        self.assertEqual(explanation, "A complete supplementary explanation.")
        self.assertTrue(any("output_tokens=1300" in message for message in logs.output))
        self.assertTrue(any("output_chars=" in message for message in logs.output))

    def test_primary_failure_uses_fallback_model_with_same_groq_client_settings(self) -> None:
        fallback_model = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(
                content="<think>hidden thought</think><|final|>Fallback explanation."
            ))
        )
        with (
            patch("app.qwen_explainer.QWEN_API_KEY", "shared-groq-key"),
            patch("app.qwen_explainer.QWEN_BASE_URL", None),
            patch("app.qwen_explainer.QWEN_EXPLAINER_MODEL", "qwen/qwen3.8-27b"),
            patch(
                "app.qwen_explainer.QWEN_EXPLAINER_FALLBACK_MODEL",
                "openai/gpt-oss-20b",
            ),
            patch(
                "langchain_groq.ChatGroq",
                side_effect=[RuntimeError("primary unavailable"), fallback_model],
            ) as factory,
        ):
            explanation = asyncio.run(
                qwen_explainer.generate_explanation(
                    "Explain a mutex simply.",
                    "The PDF defines a mutex as a lock.",
                    [],
                )
            )

        self.assertEqual(explanation, "Fallback explanation.")
        self.assertEqual(factory.call_count, 2)
        self.assertEqual(
            [call.kwargs["model"] for call in factory.call_args_list],
            ["qwen/qwen3.8-27b", "openai/gpt-oss-20b"],
        )
        for call in factory.call_args_list:
            self.assertEqual(call.kwargs["groq_api_key"], "shared-groq-key")
            self.assertIsNone(call.kwargs["base_url"])
            self.assertNotIn("reasoning_format", call.kwargs)

    def test_explicit_query_request_is_allowed_on_abstention(self) -> None:
        should_explain, reason = qwen_explainer.analyze_difficulty(
            "Explain beyond the PDF: what is a semaphore?",
            "I couldn't find relevant information in the uploaded course materials.",
            [],
        )
        self.assertTrue(should_explain)
        self.assertEqual(reason, "explicit_request")

    def test_out_of_context_explicit_phrase_cannot_bypass_relevance_gate(self) -> None:
        answer = "I couldn't find relevant information in the uploaded course materials."
        should_explain, reason = qwen_explainer.analyze_difficulty(
            "Explain beyond the PDF: what is a semaphore?",
            answer,
            [],
            has_retrieved_context=False,
        )
        self.assertFalse(should_explain)
        self.assertIsNone(reason)

        should_explain, reason = qwen_explainer.analyze_difficulty(
            "What is a semaphore?",
            answer,
            [],
            has_retrieved_context=False,
            force_explain=True,
        )
        self.assertFalse(should_explain)
        self.assertIsNone(reason)

    def test_explicit_only_mode_skips_automatic_conceptual_trigger(self) -> None:
        should_explain, reason = qwen_explainer.analyze_difficulty(
            "Why does a mutex prevent races?",
            "The notes explain mutexes.",
            [],
            trigger_mode="explicit_only",
        )
        self.assertFalse(should_explain)
        self.assertIsNone(reason)

    def test_partial_pdf_coverage_allows_confusion_trigger(self) -> None:
        answer = (
            "The PDF mentions OpenMP on pages 2 and 8 but does not explain "
            "how it works in detail."
        )
        with (
            patch(
                "app.qwen_explainer._judge_implicit_confusion",
                new=AsyncMock(),
            ) as judge,
            patch(
                "app.qwen_explainer.generate_explanation",
                new=AsyncMock(return_value="A supplementary explanation."),
            ) as generate,
            patch(
                "app.qwen_explainer.generate_cross_question",
                new=AsyncMock(return_value="How does OpenMP work?"),
            ),
        ):
            result = asyncio.run(
                qwen_explainer.explain_if_needed(
                    "I can't understand OpenMP; can you explain it in detail?",
                    answer,
                    [],
                    has_retrieved_context=True,
                )
            )

        self.assertTrue(result["explanation_triggered"])
        self.assertEqual(result["trigger_reason"], "explicit_confusion_or_detail")
        judge.assert_not_awaited()
        generate.assert_awaited_once()

    def test_sparse_coverage_response_triggers_supplementary_explanation(self) -> None:
        answer = (
            "I couldn't find relevant information in the uploaded course materials "
            "to answer that question."
        )
        with (
            patch(
                "app.qwen_explainer.generate_explanation",
                new=AsyncMock(return_value="OpenMP distributes loop iterations among threads."),
            ) as generate,
            patch(
                "app.qwen_explainer.generate_cross_question",
                new=AsyncMock(return_value="How does OpenMP distribute loop iterations?"),
            ),
        ):
            result = asyncio.run(
                qwen_explainer.explain_if_needed(
                    "What is OpenMP?",
                    answer,
                    [],
                    has_retrieved_context=True,
                )
            )

        self.assertTrue(result["explanation_triggered"])
        self.assertEqual(result["trigger_reason"], "insufficient_pdf_coverage")
        self.assertEqual(
            result["beyond_pdf_explanation"],
            "OpenMP distributes loop iterations among threads.",
        )
        generate.assert_awaited_once()

    def test_true_out_of_context_ambiguous_followup_skips_judge(self) -> None:
        history = [{
            "user": "What is a mutex?",
            "assistant": "A mutex is a lock.",
            "participant_id": "student-a",
        }]
        with (
            patch(
                "app.qwen_explainer._judge_implicit_confusion",
                new=AsyncMock(),
            ) as judge,
            patch(
                "app.qwen_explainer.generate_explanation",
                new=AsyncMock(),
            ) as generate,
        ):
            result = asyncio.run(
                qwen_explainer.explain_if_needed(
                    "Wait so atomic and critical do the same thing?",
                    "I couldn't find relevant information in the uploaded course materials.",
                    history,
                    has_retrieved_context=False,
                )
            )

        self.assertFalse(result["explanation_triggered"])
        self.assertIsNone(result["trigger_reason"])
        judge.assert_not_awaited()
        generate.assert_not_awaited()

    def test_ambiguous_in_context_followup_uses_groq_judge(self) -> None:
        history = [{
            "user": "What is the difference between atomic and critical sections?",
            "assistant": "The notes describe both synchronization constructs.",
            "participant_id": "private-participant-id",
        }]
        judge_model = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(content="YES"))
        )
        with (
            patch("app.qwen_explainer.QWEN_API_KEY", "shared-groq-key"),
            patch("app.qwen_explainer.QWEN_BASE_URL", None),
            patch("app.qwen_explainer.QWEN_DIFFICULTY_JUDGE_ENABLED", True),
            patch("app.qwen_explainer.QWEN_DIFFICULTY_JUDGE_MODEL", "qwen/qwen3.8-27b"),
            patch("app.qwen_explainer.QWEN_DIFFICULTY_JUDGE_TIMEOUT_SECONDS", "3"),
            patch("app.qwen_explainer.QWEN_DIFFICULTY_JUDGE_MAX_TOKENS", 16),
            patch("langchain_groq.ChatGroq", return_value=judge_model) as factory,
            patch(
                "app.qwen_explainer.generate_explanation",
                new=AsyncMock(return_value="A supplementary analogy."),
            ) as generate,
            patch(
                "app.qwen_explainer.generate_cross_question",
                new=AsyncMock(return_value="How would you apply the analogy?"),
            ),
        ):
            result = asyncio.run(
                qwen_explainer.explain_if_needed(
                    "Wait so atomic and critical do the same thing?",
                    "The slides mention both terms but lack a detailed explanation of their relationship.",
                    history,
                    has_retrieved_context=True,
                    question_turn_id="turn-a",
                )
            )

        self.assertTrue(result["explanation_triggered"])
        self.assertEqual(result["trigger_reason"], "llm_judge_confusion")
        self.assertEqual(result["beyond_pdf_explanation"], "A supplementary analogy.")
        self.assertEqual(result["question_turn_id"], "turn-a")
        factory.assert_called_once()
        self.assertEqual(factory.call_args.kwargs["model"], "qwen/qwen3.8-27b")
        self.assertEqual(factory.call_args.kwargs["groq_api_key"], "shared-groq-key")
        self.assertEqual(factory.call_args.kwargs["timeout"], 3.0)
        self.assertEqual(factory.call_args.kwargs["max_tokens"], 16)
        self.assertNotIn("reasoning_format", factory.call_args.kwargs)
        prompt = judge_model.ainvoke.await_args.args[0]
        self.assertIn("Recent anonymized room turns", prompt)
        self.assertIn("PDF answer is sparse or explicitly lacks detail: true", prompt)
        self.assertNotIn("private-participant-id", prompt)
        generate.assert_awaited_once()

    def test_judge_accepts_strict_json_boolean_verdict(self) -> None:
        self.assertTrue(qwen_explainer._judge_verdict('{"confused": true}'))
        self.assertFalse(qwen_explainer._judge_verdict('{"verdict": "NO"}'))

    def test_judge_no_or_error_fails_safe_without_qwen_call(self) -> None:
        history = [{"user": "Why are atomic sections useful?", "assistant": "They synchronize."}]
        for response, raises in (
            (SimpleNamespace(content="NO"), False),
            (None, True),
        ):
            with self.subTest(raises=raises):
                judge_model = SimpleNamespace(ainvoke=AsyncMock())
                if raises:
                    judge_model.ainvoke.side_effect = TimeoutError()
                else:
                    judge_model.ainvoke.return_value = response
                with (
                    patch("app.qwen_explainer.QWEN_DIFFICULTY_JUDGE_ENABLED", True),
                    patch("langchain_groq.ChatGroq", return_value=judge_model),
                    patch(
                        "app.qwen_explainer.generate_explanation",
                        new=AsyncMock(),
                    ) as generate,
                ):
                    result = asyncio.run(
                        qwen_explainer.explain_if_needed(
                            "Wait so atomic and critical do the same thing?",
                            "The notes mention both constructs.",
                            history,
                            has_retrieved_context=True,
                        )
                    )

                self.assertFalse(result["explanation_triggered"])
                self.assertIsNone(result["trigger_reason"])
                generate.assert_not_awaited()

    def test_explanation_generates_and_stores_a_cross_question(self) -> None:
        with (
            patch(
                "app.qwen_explainer.generate_explanation",
                new=AsyncMock(return_value="A mutex prevents simultaneous writes."),
            ),
            patch(
                "app.qwen_explainer.generate_cross_question",
                new=AsyncMock(return_value="How would a mutex prevent a race here?"),
            ) as generate_question,
        ):
            result = asyncio.run(
                qwen_explainer.explain_if_needed(
                    "Explain mutexes beyond the PDF.",
                    "The PDF defines a mutex.",
                    [],
                    force_explain=True,
                    room_id="cross-room",
                    participant_id="cross-user",
                )
            )

        self.assertEqual(
            result["cross_question"],
            "How would a mutex prevent a race here?",
        )
        generate_question.assert_awaited_once()
        action, pending = qwen_explainer.route_pending_cross_question_message(
            "cross-room",
            "cross-user",
            "Because it prevents the simultaneous writes.",
        )
        self.assertEqual(action, "answer")
        self.assertIsNotNone(pending)
        assert pending is not None
        self.assertEqual(pending["cross_question"], result["cross_question"])
        qwen_explainer.clear_pending_cross_question("cross-room", "cross-user")

    def test_cross_question_failure_uses_fallback_without_dropping_explanation(self) -> None:
        explanation = (
            "OpenMP divides loop iterations among available threads. Each thread "
            "executes its assigned work."
        )
        with (
            patch(
                "app.qwen_explainer.generate_explanation",
                new=AsyncMock(return_value=explanation),
            ),
            patch(
                "app.qwen_explainer.generate_cross_question",
                new=AsyncMock(side_effect=RuntimeError("judge unavailable")),
            ),
            self.assertLogs("app.qwen_explainer", level="WARNING"),
        ):
            result = asyncio.run(
                qwen_explainer.explain_if_needed(
                    "Explain OpenMP beyond the PDF.",
                    "The PDF mentions OpenMP.",
                    [],
                    force_explain=True,
                    room_id="cross-failure-room",
                    participant_id="cross-failure-user",
                )
            )

        self.assertEqual(result["beyond_pdf_explanation"], explanation)
        self.assertIn("OpenMP divides loop iterations", result["cross_question"])
        self.assertTrue(result["cross_question"].endswith("?"))
        qwen_explainer.clear_pending_cross_question(
            "cross-failure-room",
            "cross-failure-user",
        )

    def test_cross_question_generator_uses_fallback_and_keeps_one_question(self) -> None:
        with (
            patch(
                "app.qwen_explainer.QWEN_EXPLAINER_FALLBACK_MODEL",
                "openai/gpt-oss-20b",
            ),
            patch(
                "app.qwen_explainer._invoke_auxiliary_model",
                new=AsyncMock(side_effect=[
                    RuntimeError("judge unavailable"),
                    "Question: How would a mutex prevent a race in a shared counter? "
                    "What else would you check?",
                ]),
            ) as invoke,
        ):
            question = asyncio.run(
                qwen_explainer.generate_cross_question(
                    "Explain mutexes",
                    "A mutex serializes access to a shared counter.",
                )
            )

        self.assertEqual(
            question,
            "How would a mutex prevent a race in a shared counter?",
        )
        self.assertEqual(invoke.await_count, 2)

    def test_cross_question_generator_returns_fallback_when_models_fail(self) -> None:
        with (
            patch("app.qwen_explainer.QWEN_CROSS_QUESTION_MODEL", "judge-model"),
            patch(
                "app.qwen_explainer.QWEN_EXPLAINER_FALLBACK_MODEL",
                "fallback-model",
            ),
            patch(
                "app.qwen_explainer._invoke_auxiliary_model",
                new=AsyncMock(side_effect=RuntimeError("model unavailable")),
            ) as invoke,
            self.assertLogs("app.qwen_explainer", level="WARNING"),
        ):
            question = asyncio.run(
                qwen_explainer.generate_cross_question(
                    "Explain OpenMP",
                    "OpenMP assigns loop iterations to threads to run the loop in "
                    "parallel across available processors. Each thread completes its work.",
                )
            )

        self.assertIn("OpenMP assigns loop iterations", question)
        self.assertTrue(question.endswith("?"))
        self.assertEqual(invoke.await_count, 2)

    def test_truncated_cross_question_is_rejected_and_reformed(self) -> None:
        explanation = (
            "OpenMP (Open Multi-Processing) is a set of compiler directives, library "
            "routines, and environment variables that let programmers write parallel "
            "code for shared-memory systems."
        )
        truncated = (
            "What effect follows from this explanation's point that OpenMP "
            "(Open Multi-Processing) is a set of compiler directives, library "
            "routines, and environment variables that let programmers write "
            "parallel code for?"
        )
        with (
            patch("app.qwen_explainer._auxiliary_model_ids", return_value=["judge"]),
            patch(
                "app.qwen_explainer._invoke_auxiliary_model",
                new=AsyncMock(return_value=truncated),
            ) as invoke,
            self.assertLogs("app.qwen_explainer", level="WARNING"),
        ):
            question = asyncio.run(
                qwen_explainer.generate_cross_question(
                    "What is OpenMP?",
                    explanation,
                )
            )

        self.assertTrue(qwen_explainer._well_formed_cross_question(question))
        self.assertNotIn("for?", question.lower())
        self.assertNotIn("...", question)
        self.assertEqual(question.count("?"), 1)
        invoke.assert_awaited_once()

    def test_cross_question_cleaner_extracts_json_alias_with_markdown_noise(self) -> None:
        content = (
            "Generated question:\n```json\n"
            '{"checkQuestion":"**How does OpenMP distribute loop iterations?**"}\n'
            "```"
        )
        self.assertEqual(
            qwen_explainer._clean_cross_question(content),
            "How does OpenMP distribute loop iterations?",
        )

    def test_generic_cross_question_is_replaced_with_explanation_specific_question(self) -> None:
        explanation = (
            "OpenMP distributes loop iterations among threads. A shared-variable "
            "race can occur when multiple threads update the same value."
        )
        generic_question = (
            "How would you apply the main idea in this explanation to a concrete example?"
        )
        with (
            patch("app.qwen_explainer.QWEN_CROSS_QUESTION_MODEL", "judge-model"),
            patch(
                "app.qwen_explainer.QWEN_EXPLAINER_FALLBACK_MODEL",
                "fallback-model",
            ),
            patch(
                "app.qwen_explainer._invoke_auxiliary_model",
                new=AsyncMock(return_value=generic_question),
            ) as invoke,
            self.assertLogs("app.qwen_explainer", level="WARNING"),
        ):
            question = asyncio.run(
                qwen_explainer.generate_cross_question(
                    "Explain OpenMP shared-variable races",
                    explanation,
                )
            )

        self.assertNotEqual(question, generic_question)
        self.assertIn("shared-variable race", question)
        self.assertEqual(invoke.await_count, 2)

    def test_understanding_evaluator_returns_each_structured_status(self) -> None:
        pending = {
            "cross_question": "How does a mutex prevent a race?",
            "explanation": "A mutex allows only one thread to enter the critical section.",
        }
        cases = (
            (
                "understood",
                "It lets one thread enter at a time.",
                ["Identified that the lock serializes entry."],
                [],
                "Apply this to two threads updating a shared counter.",
                None,
            ),
            (
                "partial_or_misconception",
                "It makes every thread run at once.",
                ["Recognized that the lock affects thread access."],
                ["A mutex does not make all threads run simultaneously."],
                "Explain how the mutex controls entry to the critical section.",
                "What can happen if two threads update the counter at once?",
            ),
            (
                "unsure",
                "I'm not sure.",
                [],
                ["No mechanism for preventing the race was described."],
                "Review what shared state the mutex protects.",
                "Which thread is allowed to enter the critical section?",
            ),
        )
        for status, answer, accurate, missing, next_step, nudge in cases:
            with self.subTest(status=status):
                response = json.dumps({
                    "understanding_status": status,
                    "accurate_points": accurate,
                    "missing_or_unclear": missing,
                    "next_step": next_step,
                    "follow_up_nudge": nudge,
                })
                with patch(
                    "app.qwen_explainer._invoke_auxiliary_model",
                    new=AsyncMock(return_value=response),
                ) as invoke:
                    result = asyncio.run(
                        qwen_explainer.evaluate_cross_question_reply(
                            pending,
                            answer,
                        )
                    )

                self.assertEqual(result["understanding_status"], status)
                self.assertIn("Accurate:", result["understanding_feedback"])
                self.assertIn("Next step:", result["understanding_feedback"])
                if missing:
                    self.assertIn("Missing/unclear:", result["understanding_feedback"])
                self.assertEqual(result["follow_up_nudge"], nudge)
                self.assertEqual(result["cross_question"], pending["cross_question"])
                invoke.assert_awaited_once()

    def test_understanding_parser_accepts_fenced_json_and_common_field_aliases(self) -> None:
        content = (
            "<think>Short internal reasoning should not leak.</think>\n"
            "Evaluation result:\n```json\n"
            "{\n"
            '  "status": "partially understood",\n'
            '  "what_student_got_right": ["Identified that the lock controls access."],\n'
            '  "what_to_improve": "Explain how the lock serializes writers.",\n'
            '  "suggested_next_step": "Compare two writes to the same counter.",\n'
            '  "targeted_question": "What happens when both threads write at once?"\n'
            "}\n```\n"
            "End of evaluation."
        )

        parsed = qwen_explainer._parse_understanding_feedback(content)

        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["understanding_status"], "partial_or_misconception")
        self.assertIn("Identified that the lock controls access", parsed["understanding_feedback"])
        self.assertIn("Explain how the lock serializes writers", parsed["understanding_feedback"])
        self.assertEqual(
            parsed["follow_up_nudge"],
            "What happens when both threads write at once?",
        )

    def test_evaluator_accepts_formatting_noise_without_using_fallback_model(self) -> None:
        pending = {
            "cross_question": "How does a mutex prevent a race?",
            "explanation": "A mutex serializes access to shared state.",
        }
        wrapped_response = (
            "Here is the evaluation:\n```json\n"
            '{"status":"correct","correct_points":["It allows only one writer at a time."],'
            '"missed_points":[],"next_step":"Apply this to a shared counter.",'
            '"follow_up_question":null}\n```'
        )
        with (
            patch(
                "app.qwen_explainer._evaluation_model_ids",
                return_value=["configured-evaluator"],
            ),
            patch(
                "app.qwen_explainer._invoke_auxiliary_model",
                new=AsyncMock(return_value=wrapped_response),
            ) as invoke,
        ):
            result = asyncio.run(
                qwen_explainer.evaluate_cross_question_reply(
                    pending,
                    "Only one thread can write at a time.",
                )
            )

        self.assertEqual(result["understanding_status"], "understood")
        self.assertIn("only one writer", result["understanding_feedback"])
        invoke.assert_awaited_once()

    def test_malformed_or_empty_feedback_is_rejected_and_fails_safely(self) -> None:
        for content in (
            "not JSON",
            '```json\n{"status":"understood","accurate_points":[" "],'
            '"missing_or_unclear":[],"next_step":"Continue."}\n```',
            '{"status":"understood","accurate_points":[],"missing_or_unclear":[]}',
        ):
            with self.subTest(content=content):
                self.assertIsNone(qwen_explainer._parse_understanding_feedback(content))

        pending = {
            "cross_question": "How does a mutex prevent a race?",
            "explanation": "A mutex serializes access to shared state.",
        }
        with (
            patch(
                "app.qwen_explainer._evaluation_model_ids",
                return_value=["configured-evaluator"],
            ),
            patch(
                "app.qwen_explainer._invoke_auxiliary_model",
                new=AsyncMock(return_value="```json\n{\"status\":\"understood\"}\n```"),
            ),
            self.assertLogs("app.qwen_explainer", level="ERROR"),
        ):
            result = asyncio.run(
                qwen_explainer.evaluate_cross_question_reply(
                    pending,
                    "I know it is a lock.",
                )
            )

        self.assertTrue(result["evaluation_failed"])
        self.assertEqual(result["understanding_status"], "unsure")
        self.assertEqual(
            result["understanding_feedback"],
            "I couldn't assess that response just now.",
        )

    def test_evaluator_uses_dedicated_groq_model_timeout_and_token_budget(self) -> None:
        response_json = json.dumps({
            "understanding_status": "partial_or_misconception",
            "accurate_points": ["Identified that the lock controls access."],
            "missing_or_unclear": ["Did not explain how it serializes writers."],
            "next_step": "Compare two writes to the same counter.",
            "follow_up_nudge": "What happens if both threads write at once?",
        })
        model = SimpleNamespace(
            ainvoke=AsyncMock(return_value=SimpleNamespace(content=response_json))
        )
        pending = {
            "cross_question": "How does a mutex prevent a race?",
            "explanation": "A mutex serializes access to shared state.",
        }
        with (
            patch("app.qwen_explainer.QWEN_API_KEY", "shared-groq-key"),
            patch("app.qwen_explainer.QWEN_BASE_URL", None),
            patch(
                "app.qwen_explainer.QWEN_CROSS_QUESTION_EVALUATOR_MODEL",
                "qwen/qwen3.8-27b",
            ),
            patch("app.qwen_explainer.QWEN_EXPLAINER_FALLBACK_MODEL", ""),
            patch(
                "app.qwen_explainer.QWEN_CROSS_QUESTION_EVALUATOR_TIMEOUT_SECONDS",
                "22",
            ),
            patch(
                "app.qwen_explainer.QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS",
                "300",
            ),
            patch("langchain_groq.ChatGroq", return_value=model) as factory,
        ):
            result = asyncio.run(
                qwen_explainer.evaluate_cross_question_reply(
                    pending,
                    "The lock makes sure only one writer can access it.",
                )
            )

        factory.assert_called_once_with(
            model="qwen/qwen3.8-27b",
            groq_api_key="shared-groq-key",
            base_url=None,
            timeout=22.0,
            temperature=0.0,
            max_tokens=300,
        )
        self.assertIn("Identified that the lock controls access", result["understanding_feedback"])
        self.assertIn("Did not explain how it serializes writers", result["understanding_feedback"])
        self.assertIn("Next step:", result["understanding_feedback"])
        self.assertEqual(
            result["follow_up_nudge"],
            "What happens if both threads write at once?",
        )

    def test_evaluator_logs_upstream_exceptions_and_status_before_safe_fallback(self) -> None:
        rate_limit_error = RuntimeError("Groq rate limit")
        rate_limit_error.status_code = 429
        pending = {
            "cross_question": "How does a mutex prevent a race?",
            "explanation": "A mutex serializes access to shared state.",
        }
        with (
            patch(
                "app.qwen_explainer.QWEN_CROSS_QUESTION_EVALUATOR_MODEL",
                "evaluator-model",
            ),
            patch("app.qwen_explainer.QWEN_EXPLAINER_FALLBACK_MODEL", "fallback-model"),
            patch(
                "app.qwen_explainer._invoke_auxiliary_model",
                new=AsyncMock(side_effect=[
                    rate_limit_error,
                    TimeoutError("evaluation deadline exceeded"),
                ]),
            ),
            self.assertLogs("app.qwen_explainer", level="WARNING") as logs,
        ):
            result = asyncio.run(
                qwen_explainer.evaluate_cross_question_reply(
                    pending,
                    "Because it prevents concurrent writes.",
                )
            )

        self.assertEqual(result["understanding_status"], "unsure")
        self.assertEqual(
            result["understanding_feedback"],
            "I couldn't assess that response just now.",
        )
        self.assertTrue(any("Groq rate limit" in message for message in logs.output))
        self.assertTrue(any("status_code=429" in message for message in logs.output))
        self.assertTrue(any("evaluation deadline exceeded" in message for message in logs.output))

    def test_understanding_evaluation_falls_back_then_fails_safely(self) -> None:
        pending = {
            "cross_question": "When would a mutex be needed?",
            "explanation": "A mutex protects shared state from concurrent writes.",
        }
        valid_response = json.dumps({
            "understanding_status": "understood",
            "accurate_points": ["The mutex serializes access to shared state."],
            "missing_or_unclear": [],
            "next_step": "Apply the rule to a shared counter.",
            "follow_up_nudge": None,
        })
        with patch(
            "app.qwen_explainer._invoke_auxiliary_model",
            new=AsyncMock(side_effect=[TimeoutError(), valid_response]),
        ) as invoke:
            result = asyncio.run(
                qwen_explainer.evaluate_cross_question_reply(
                    pending,
                    "Because it prevents concurrent writes.",
                )
            )
        self.assertEqual(result["understanding_status"], "understood")
        self.assertIn("serializes access", result["understanding_feedback"])
        self.assertEqual(invoke.await_count, 2)

        with patch(
            "app.qwen_explainer._invoke_auxiliary_model",
            new=AsyncMock(side_effect=TimeoutError()),
        ) as invoke:
            result = asyncio.run(
                qwen_explainer.evaluate_cross_question_reply(
                    pending,
                    "Because it prevents concurrent writes.",
                )
            )
        self.assertEqual(result["understanding_status"], "unsure")
        self.assertIsNone(result["follow_up_nudge"])
        self.assertEqual(invoke.await_count, 2)

    def test_pending_cross_question_expires_on_ttl_or_topic_switch(self) -> None:
        with (
            patch("app.qwen_explainer.QWEN_CROSS_QUESTION_TTL_SECONDS", "10"),
            patch("app.qwen_explainer.time.time", return_value=100.0),
        ):
            qwen_explainer.store_pending_cross_question(
                "ttl-room",
                "ttl-user",
                "Explain mutex and critical sections",
                "A mutex protects a critical section from competing writes.",
                "How does the mutex prevent a race?",
            )
        with patch("app.qwen_explainer.time.time", return_value=111.0):
            self.assertEqual(
                qwen_explainer.route_pending_cross_question_message(
                    "ttl-room",
                    "ttl-user",
                    "Because it serializes updates.",
                ),
                ("none", None),
            )

        qwen_explainer.store_pending_cross_question(
            "switch-room",
            "switch-user",
            "Explain mutexes and critical sections",
            "A mutex protects shared state.",
            "How does it prevent a race?",
        )
        self.assertEqual(
            qwen_explainer.route_pending_cross_question_message(
                "switch-room",
                "switch-user",
                "What is the TLB?",
            ),
            ("none", None),
        )
        self.assertEqual(
            qwen_explainer.route_pending_cross_question_message(
                "switch-room",
                "switch-user",
                "Because it serializes access.",
            ),
            ("none", None),
        )

        qwen_explainer.store_pending_cross_question(
            "switch-room",
            "switch-user",
            "Explain mutexes and critical sections",
            "A mutex protects shared state.",
            "How does it prevent a race?",
        )
        self.assertEqual(
            qwen_explainer.route_pending_cross_question_message(
                "switch-room",
                "switch-user",
                "What is the TLB and how does it work?",
            ),
            ("none", None),
        )

    def test_understood_reply_clears_pending_check_immediately(self) -> None:
        qwen_explainer.store_pending_cross_question(
            "understood-room",
            "understood-user",
            "Explain mutexes",
            "A mutex serializes access to shared state.",
            "How does a mutex prevent a race?",
        )
        action, pending = qwen_explainer.route_pending_cross_question_message(
            "understood-room",
            "understood-user",
            "Because it serializes access to shared state.",
        )
        self.assertEqual(action, "answer")
        assert pending is not None
        feedback = qwen_explainer.complete_cross_question_attempt(
            "understood-room",
            "understood-user",
            {
                "understanding_status": "understood",
                "understanding_feedback": "Correct.",
                "missing_or_unclear": [],
                "follow_up_nudge": None,
            },
        )
        self.assertTrue(feedback["loop_closed"])
        self.assertEqual(
            qwen_explainer.route_pending_cross_question_message(
                "understood-room",
                "understood-user",
                "Because it serializes access.",
            ),
            ("none", None),
        )

    def test_partial_and_unsure_replies_progress_then_clear_at_attempt_limit(self) -> None:
        with patch("app.qwen_explainer.QWEN_CROSS_QUESTION_MAX_ATTEMPTS", "3"):
            qwen_explainer.store_pending_cross_question(
                "turn-room",
                "turn-user",
                "Explain atomic and critical sections",
                "Atomic operations avoid waiting while critical sections use mutual exclusion.",
                "How does atomic avoid waiting compared with a critical section?",
            )
            for attempt in range(1, 4):
                action, pending = qwen_explainer.route_pending_cross_question_message(
                    "turn-room",
                    "turn-user",
                    "Atomic avoids waiting, but I am unsure how it differs from critical.",
                )
                self.assertEqual(action, "answer")
                assert pending is not None
                result = qwen_explainer.complete_cross_question_attempt(
                    "turn-room",
                    "turn-user",
                    {
                        "understanding_status": (
                            "unsure" if attempt == 1 else "partial_or_misconception"
                        ),
                        "understanding_feedback": "The distinction is incomplete.",
                        "missing_or_unclear": ["critical sections make others wait"],
                        "follow_up_nudge": "What happens to other threads during a critical section?",
                    },
                )
                self.assertEqual(result["attempt_count"], attempt)
                self.assertEqual(
                    result["attempts_remaining"],
                    3 - attempt,
                )
                if attempt < 3:
                    self.assertFalse(result["loop_closed"])
                    self.assertEqual(
                        result["active_follow_up_question"],
                        "What happens to other threads during a critical section?",
                    )
                else:
                    self.assertTrue(result["loop_closed"])
                    self.assertIsNone(result["active_follow_up_question"])
            self.assertEqual(
                qwen_explainer.route_pending_cross_question_message(
                    "turn-room",
                    "turn-user",
                    "Because other threads wait.",
                ),
                ("none", None),
            )

    def test_gap_clarification_keeps_pending_check_open(self) -> None:
        qwen_explainer.store_pending_cross_question(
            "clarify-room",
            "clarify-user",
            "Explain atomic and critical sections",
            "Atomic operations avoid waiting; critical sections use mutual exclusion.",
            "How does atomic differ from a critical section?",
        )
        action, pending = qwen_explainer.route_pending_cross_question_message(
            "clarify-room",
            "clarify-user",
            "Atomic is indivisible, so it prevents interleaving.",
        )
        self.assertEqual(action, "answer")
        assert pending is not None
        partial_feedback = qwen_explainer.complete_cross_question_attempt(
            "clarify-room",
            "clarify-user",
            {
                "understanding_status": "partial_or_misconception",
                "understanding_feedback": "The result is correct, but the mechanism is unclear.",
                "missing_or_unclear": ["indivisible updates prevent interleaving"],
                "follow_up_nudge": "Why do indivisible updates prevent interleaving?",
            },
        )
        self.assertFalse(partial_feedback["loop_closed"])
        action, pending = qwen_explainer.route_pending_cross_question_message(
            "clarify-room",
            "clarify-user",
            "Why do indivisible updates prevent interleaving?",
        )
        self.assertEqual(action, "clarification")
        assert pending is not None
        with patch(
            "app.qwen_explainer._invoke_auxiliary_model",
            new=AsyncMock(return_value="Atomic updates complete as one indivisible operation."),
        ) as invoke:
            answer = asyncio.run(
                qwen_explainer.answer_cross_question_clarification(
                    pending,
                    "Why do indivisible updates prevent interleaving?",
                )
            )
        self.assertIn("indivisible", answer)
        self.assertIn("indivisible updates prevent interleaving", invoke.call_args.args[1])
        invoke.assert_awaited_once()
        self.assertEqual(
            qwen_explainer.route_pending_cross_question_message(
                "clarify-room",
                "clarify-user",
                "Atomic updates prevent interleaving because each is indivisible.",
            )[0],
            "answer",
        )

    def test_failed_evaluation_does_not_consume_a_retry(self) -> None:
        qwen_explainer.store_pending_cross_question(
            "failure-room",
            "failure-user",
            "Explain mutexes",
            "A mutex serializes access to shared state.",
            "How does a mutex prevent a race?",
        )
        action, pending = qwen_explainer.route_pending_cross_question_message(
            "failure-room",
            "failure-user",
            "Because it serializes access.",
        )
        self.assertEqual(action, "answer")
        assert pending is not None
        feedback = qwen_explainer.complete_cross_question_attempt(
            "failure-room",
            "failure-user",
            {
                "understanding_status": "unsure",
                "understanding_feedback": "I couldn't assess that response just now.",
                "follow_up_nudge": None,
                "evaluation_failed": True,
            },
        )
        self.assertEqual(feedback["attempt_count"], 0)
        self.assertFalse(feedback["loop_closed"])
        self.assertEqual(
            qwen_explainer.route_pending_cross_question_message(
                "failure-room",
                "failure-user",
                "Because it serializes access.",
            )[0],
            "answer",
        )

    def test_clarification_fallback_uses_only_saved_context(self) -> None:
        pending = {
            "topic": "OpenMP atomic operations",
            "supplementary_explanation": "Atomic updates are indivisible.",
            "last_gap_summary": "The student is unsure how atomic avoids races.",
            "cross_question": "How does atomic avoid a race?",
        }
        with patch(
            "app.qwen_explainer._invoke_auxiliary_model",
            new=AsyncMock(side_effect=TimeoutError()),
        ), self.assertLogs("app.qwen_explainer", level="WARNING"):
            result = asyncio.run(
                qwen_explainer.answer_cross_question_clarification(
                    pending,
                    "Why does atomic avoid a race?",
                )
            )
        self.assertIn("The student is unsure", result)

    def test_skip_clears_pending_check(self) -> None:
        qwen_explainer.store_pending_cross_question(
            "skip-room",
            "skip-user",
            "Explain mutexes",
            "A mutex serializes access.",
            "How does a mutex prevent a race?",
        )
        action, pending = qwen_explainer.route_pending_cross_question_message(
            "skip-room",
            "skip-user",
            "skip this",
        )
        self.assertEqual(action, "skipped")
        self.assertIsNotNone(pending)
        self.assertEqual(
            qwen_explainer.route_pending_cross_question_message(
                "skip-room",
                "skip-user",
                "Because it serializes access.",
            ),
            ("none", None),
        )

    def test_explicit_related_question_is_not_mistaken_for_a_check_reply(self) -> None:
        qwen_explainer.store_pending_cross_question(
            "question-room",
            "question-user",
            "Explain OpenMP shared-variable behavior",
            "OpenMP threads can race when they update a shared variable.",
            "What can happen when two threads update the same variable?",
        )

        action, pending = qwen_explainer.route_pending_cross_question_message(
                "question-room",
                "question-user",
                "Does OpenMP synchronize shared variables automatically?",
            )
        self.assertEqual(action, "clarification")
        self.assertIsNotNone(pending)
        action, pending = qwen_explainer.route_pending_cross_question_message(
            "question-room",
            "question-user",
            "Because both threads can update the same value at once.",
        )

        self.assertEqual(action, "answer")
        self.assertIsNotNone(pending)
        assert pending is not None
        self.assertEqual(
            pending["cross_question"],
            "What can happen when two threads update the same variable?",
        )


if __name__ == "__main__":
    unittest.main()
