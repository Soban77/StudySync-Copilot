import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from app.main import evaluate_cross_question
from app.schemas import EvaluateCrossQuestionRequest


class CrossQuestionEndpointTests(unittest.TestCase):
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
            {"action": "none", "evaluated": False, "handled": False},
        )
        handle.assert_awaited_once_with("room-a", "student-a", request.reply)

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
        with patch(
            "app.qwen_explainer.handle_pending_cross_question_message",
            new=AsyncMock(return_value=feedback),
        ) as handle:
            result = asyncio.run(evaluate_cross_question(request))

        self.assertEqual(
            result,
            {**feedback, "evaluated": True, "handled": True},
        )
        handle.assert_awaited_once_with("room-a", "student-a", request.reply)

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
            {**clarification, "evaluated": False, "handled": True},
        )


if __name__ == "__main__":
    unittest.main()
