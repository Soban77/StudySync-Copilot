import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from app.main import ask, evaluate_cross_question
from app.schemas import AskRequest, EvaluateCrossQuestionRequest


class CrossQuestionEndpointTests(unittest.TestCase):
    def test_ask_forwards_question_turn_id_and_returns_it_in_stream_events(self) -> None:
        observed = {}

        async def fake_stream_answer(
            _room_id,
            _question,
            *,
            participant_id=None,
            force_explain=False,
            question_turn_id=None,
            recent_room_messages=None,
        ):
            observed["question_turn_id"] = question_turn_id
            yield {"type": "token", "text": "grounded answer"}

        async def collect_body(response):
            return [chunk async for chunk in response.body_iterator]

        request = AskRequest(
            room_id="room-a",
            question="Explain the concept",
            participant_id="student-a",
            question_turn_id="turn-a",
        )
        with patch("app.main.stream_answer", new=fake_stream_answer):
            response = asyncio.run(ask(request))
            body = asyncio.run(collect_body(response))

        self.assertEqual(observed["question_turn_id"], "turn-a")
        self.assertIn('"question_turn_id": "turn-a"', body[0])

    def test_reply_without_pending_question_is_not_evaluated(self) -> None:
        request = EvaluateCrossQuestionRequest(
            room_id="room-a",
            participant_id="student-a",
            reply="An unrelated message.",
        )
        with patch(
            "app.qwen_explainer.handle_pending_cross_question_message",
            new=AsyncMock(return_value={"action": "none"}),
        ) as handle:
            result = asyncio.run(evaluate_cross_question(request))

        self.assertEqual(
            result,
            {"action": "none", "evaluated": False, "resolved": False, "handled": False},
        )
        handle.assert_awaited_once_with("room-a", "student-a", request.reply, [])

    def test_reply_with_pending_question_returns_private_feedback(self) -> None:
        request = EvaluateCrossQuestionRequest(
            room_id="room-a",
            participant_id="student-a",
            reply="The lock prevents simultaneous writes.",
        )
        feedback = {
            "action": "answer",
            "understanding_status": "understood",
            "understanding_feedback": "That captures the key idea.",
            "follow_up_nudge": None,
            "attempt_count": 1,
            "attempts_remaining": 0,
            "loop_closed": True,
        }
        quiz = {
            "mode": "followup",
            "difficulty": "followup",
            "questions": [{
                "question": "What does the lock prevent?",
                "options": [
                    "Simultaneous writes",
                    "All reads",
                    "Network failures",
                    "Process creation",
                ],
                "correct_option": "A",
                "explanation": "The lock serializes access to the shared write.",
            }],
        }
        with (
            patch(
                "app.qwen_explainer.handle_pending_cross_question_message",
                new=AsyncMock(return_value=feedback),
            ) as handle,
            patch(
                "app.quiz_generator.generate_quiz",
                new=AsyncMock(),
            ),
            patch("app.quiz_generator.quiz_payload", return_value=quiz),
        ):
            result = asyncio.run(evaluate_cross_question(request))

        self.assertEqual(
            result,
            {**feedback, "quiz_offer": quiz, "evaluated": True, "resolved": False, "handled": True},
        )
        handle.assert_awaited_once_with("room-a", "student-a", request.reply, [])

    def test_clarifying_question_returns_private_action_without_marking_answer_evaluated(self) -> None:
        request = EvaluateCrossQuestionRequest(
            room_id="room-a",
            participant_id="student-a",
            reply="Why does atomic avoid waiting?",
        )
        clarification = {
            "action": "clarification",
            "private_answer": "Atomic updates complete as one operation.",
            "attempts_remaining": 3,
            "cross_question": "How does atomic avoid waiting?",
        }
        with patch(
            "app.qwen_explainer.handle_pending_cross_question_message",
            new=AsyncMock(return_value=clarification),
        ):
            result = asyncio.run(evaluate_cross_question(request))

        self.assertEqual(
            result,
            {**clarification, "evaluated": False, "resolved": False, "handled": True},
        )


if __name__ == "__main__":
    unittest.main()
