import asyncio
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.main import evaluate_cross_question, generate_document_quiz
from app.quiz_generator import (
    QuizGeneration,
    QuizGenerationRateLimitError,
    QuizQuestionCountError,
    parse_quiz_json,
)
from app.schemas import EvaluateCrossQuestionRequest, GenerateQuizRequest


def question(index: int) -> dict[str, object]:
    return {
        "question": f"Question {index}?",
        "options": [f"Option {index}-{letter}" for letter in "ABCD"],
        "correct_option": "A",
        "explanation": f"Explanation {index}.",
    }


def quiz_payload(mode: str, difficulty: str, count: int) -> dict[str, object]:
    return {
        "mode": mode,
        "difficulty": difficulty,
        "questions": [question(index) for index in range(count)],
    }


class QuizGeneratorTests(unittest.TestCase):
    def test_followup_schema_accepts_one_to_three_questions(self) -> None:
        for count in (1, 2, 3):
            with self.subTest(count=count):
                result = parse_quiz_json(
                    json.dumps(quiz_payload("followup", "followup", count)),
                    mode="followup",
                    difficulty="followup",
                )
                self.assertEqual(len(result.questions), count)

    def test_followup_generation_is_capped_at_three_and_rejects_empty_output(self) -> None:
        capped = parse_quiz_json(
            json.dumps(quiz_payload("followup", "followup", 4)),
            mode="followup",
            difficulty="followup",
        )
        self.assertEqual(len(capped.questions), 3)

        with self.assertRaises(ValueError):
            parse_quiz_json(
                json.dumps(quiz_payload("followup", "followup", 0)),
                mode="followup",
                difficulty="followup",
            )

    def test_parser_normalizes_dict_options_and_letter_answers(self) -> None:
        payload = quiz_payload("followup", "followup", 1)
        payload["questions"] = [{
            "question": "Which option is correct?",
            "options": {
                "D": "fourth",
                "B": "second",
                "A": "first",
                "C": "third",
            },
            "correct_answer": "B",
            "explanation": "The second option is correct.",
        }]

        result = parse_quiz_json(
            json.dumps(payload),
            mode="followup",
            difficulty="followup",
        )

        self.assertEqual(result.questions[0].options, ["first", "second", "third", "fourth"])
        self.assertEqual(result.questions[0].correct_option, "B")

    def test_parser_normalizes_letter_correct_index_for_list_options(self) -> None:
        payload = quiz_payload("followup", "followup", 1)
        question_payload = question(1)
        question_payload.pop("correct_option")
        question_payload["correct_index"] = "C"
        payload["questions"] = [question_payload]

        result = parse_quiz_json(
            json.dumps(payload),
            mode="followup",
            difficulty="followup",
        )

        self.assertEqual(result.questions[0].correct_option, "C")

    def test_general_schema_accepts_ten_questions_at_each_difficulty(self) -> None:
        for difficulty in ("easy", "medium", "hard"):
            with self.subTest(difficulty=difficulty):
                result = parse_quiz_json(
                    json.dumps(quiz_payload("general", difficulty, 10)),
                    mode="general",
                    difficulty=difficulty,
                )
                self.assertEqual(len(result.questions), 10)

    def test_parser_strips_fences_and_extracts_json_object_from_commentary(self) -> None:
        response = "Here is the quiz:\n```json\n" + json.dumps(
            quiz_payload("followup", "followup", 1)
        ) + "\n```\nDone."
        result = parse_quiz_json(response, mode="followup", difficulty="followup")
        self.assertEqual(result.questions[0].question, "Question 0?")

    def test_parser_coerces_string_page_anchor_and_drops_unparseable_anchor(self) -> None:
        payload = quiz_payload("followup", "followup", 1)
        payload["questions"][0].update({
            "source_doc_id": "document-123",
            "page_anchor": r"OpenMP_chapter_5_(a).pdf:14",
        })
        parsed = parse_quiz_json(json.dumps(payload), mode="followup", difficulty="followup")
        self.assertEqual(parsed.questions[0].source_doc_id, "document-123")
        self.assertEqual(parsed.questions[0].page_anchor.model_dump(), {
            "document_id": "document-123",
            "filename": "OpenMP_chapter_5_(a).pdf",
            "page": 14,
        })

        payload["questions"][0]["page_anchor"] = "not-a-page-anchor"
        parsed_without_anchor = parse_quiz_json(
            json.dumps(payload), mode="followup", difficulty="followup",
        )
        self.assertIsNone(parsed_without_anchor.questions[0].page_anchor)

    def test_schema_rejects_bad_count_options_extra_fields_and_wrong_mode(self) -> None:
        invalid_cases = [
            (quiz_payload("general", "easy", 9), "general", "easy"),
            (quiz_payload("general", "easy", 10) | {"unexpected": True}, "general", "easy"),
            (
                {
                    **quiz_payload("followup", "followup", 1),
                    "questions": [{
                        **question(1),
                        "options": ["same", "same", "third", "fourth"],
                    }],
                },
                "followup",
                "followup",
            ),
            (quiz_payload("general", "hard", 10), "general", "easy"),
        ]
        for value, mode, difficulty in invalid_cases:
            with self.subTest(value=value, mode=mode, difficulty=difficulty):
                with self.assertRaises(ValueError):
                    parse_quiz_json(json.dumps(value), mode=mode, difficulty=difficulty)

    def test_cross_question_evaluation_offers_quiz_without_starting_it(self) -> None:
        request = EvaluateCrossQuestionRequest(
            room_id="room-a",
            participant_id="student-a",
            reply="An evaluated answer.",
        )
        feedback = {
            "action": "answer",
            "loop_closed": True,
            "understanding_status": "understood",
            "understanding_feedback": "That is correct.",
            "quiz_context": {
                "beyond_pdf_explanation": "A supplementary explanation.",
                "cross_question": "Can the learner explain the missing concept?",
            },
        }
        generated = QuizGeneration.model_validate(
            quiz_payload("followup", "followup", 3)
        )
        with (
            patch(
                "app.qwen_explainer.handle_pending_cross_question_message",
                new=AsyncMock(return_value=feedback),
            ),
            patch(
                "app.quiz_generator.generate_quiz",
                new=AsyncMock(return_value=generated),
            ) as generate,
        ):
            result = asyncio.run(evaluate_cross_question(request))

        self.assertEqual(result["action"], "answer")
        self.assertEqual(len(result["quiz_offer"]["questions"]), 3)
        self.assertNotIn("status", result)
        generate.assert_awaited_once()
        context = generate.await_args.args[0]
        self.assertEqual(context.mode, "followup")
        self.assertEqual(context.difficulty, "followup")
        self.assertEqual(context.passages[:2], [
            "Beyond-the-PDF explanation: A supplementary explanation.",
            "Understanding check: Can the learner explain the missing concept?",
        ])
        self.assertEqual(context.learner_answer, request.reply)

    def test_cross_question_evaluation_returns_clean_rate_limit_notice(self) -> None:
        request = EvaluateCrossQuestionRequest(
            room_id="room-a",
            participant_id="student-a",
            reply="An evaluated answer.",
        )
        feedback = {
            "action": "answer",
            "loop_closed": True,
            "understanding_status": "understood",
            "understanding_feedback": "That is correct.",
            "quiz_context": {
                "beyond_pdf_explanation": "A supplementary explanation.",
                "cross_question": "Can the learner explain the concept?",
            },
        }
        with (
            patch("app.qwen_explainer.handle_pending_cross_question_message", new=AsyncMock(return_value=feedback)),
            patch("app.quiz_generator.generate_quiz", new=AsyncMock(side_effect=QuizGenerationRateLimitError("Quiz generation is temporarily rate-limited."))),
        ):
            result = asyncio.run(evaluate_cross_question(request))
        self.assertEqual(result["action"], "answer")
        self.assertEqual(result["understanding_feedback"], "That is correct.")
        self.assertIn("rate-limited", result["quiz_offer_error"])

    def test_document_quiz_rate_limit_returns_http_429(self) -> None:
        from fastapi import HTTPException

        request = GenerateQuizRequest(room_id="room-a", document_id="doc-a", difficulty="easy")
        with (
            patch("app.rag.quiz_document_passages", return_value=["Indexed passage"]),
            patch("app.quiz_generator.generate_quiz", new=AsyncMock(side_effect=QuizGenerationRateLimitError("Quiz generation is temporarily rate-limited."))),
        ):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(generate_document_quiz(request))
        self.assertEqual(raised.exception.status_code, 429)
        self.assertIn("rate-limited", raised.exception.detail)

    def test_general_generation_uses_only_indexed_document_context(self) -> None:
        request = GenerateQuizRequest(
            room_id="room-a",
            document_id="document-a",
            difficulty="hard",
        )
        generated = QuizGeneration.model_validate(quiz_payload("general", "hard", 10))
        with (
            patch(
                "app.rag.quiz_document_passages",
                return_value=['{"page":1,"text":"Indexed passage"}'],
            ) as passages,
            patch(
                "app.quiz_generator.generate_quiz",
                new=AsyncMock(return_value=generated),
            ) as generate,
        ):
            result = asyncio.run(generate_document_quiz(request))

        passages.assert_called_once_with("room-a", "document-a")
        self.assertEqual(len(result["questions"]), 10)
        self.assertEqual(generate.await_args.args[0].passages, ['{"page":1,"text":"Indexed passage"}'])

    def test_document_quiz_invalid_json_maps_to_http_502(self) -> None:
        from fastapi import HTTPException

        request = GenerateQuizRequest(room_id="room-a", document_id="doc-a", difficulty="easy")
        with (
            patch("app.rag.quiz_document_passages", return_value=["Indexed passage"]),
            patch("app.quiz_generator.generate_quiz", new=AsyncMock(
                side_effect=ValueError("Quiz generator returned invalid JSON")
            )),
        ):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(generate_document_quiz(request))
        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn("invalid response", raised.exception.detail)

    def test_document_quiz_endpoint_coerces_string_page_anchor(self) -> None:
        request = GenerateQuizRequest(room_id="room-a", document_id="doc-openmp", difficulty="medium")
        payload = quiz_payload("general", "medium", 10)
        for item in payload["questions"]:
            item.update({
                "source_doc_id": "doc-openmp",
                "page_anchor": r"OpenMP_chapter_5_(a).pdf:14",
            })
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content=json.dumps(payload))))
        fake_module = ModuleType("langchain_groq")
        fake_module.ChatGroq = lambda **_kwargs: model
        with (
            patch("app.rag.quiz_document_passages", return_value=['{"page":14,"text":"OpenMP"}']),
            patch.dict(sys.modules, {"langchain_groq": fake_module}),
            patch("app.quiz_generator.QWEN_API_KEY", "test-key"),
        ):
            result = asyncio.run(generate_document_quiz(request))
        self.assertEqual(result["questions"][0]["source_doc_id"], "doc-openmp")
        self.assertEqual(result["questions"][0]["page_anchor"], {
            "document_id": "doc-openmp",
            "filename": "OpenMP_chapter_5_(a).pdf",
            "page": 14,
        })

    def test_document_quiz_endpoint_reports_count_failure_as_502(self) -> None:
        from fastapi import HTTPException

        request = GenerateQuizRequest(room_id="room-a", document_id="doc-a", difficulty="easy")
        with (
            patch("app.rag.quiz_document_passages", return_value=["Indexed passage"]),
            patch("app.quiz_generator.generate_quiz", new=AsyncMock(
                side_effect=QuizQuestionCountError(8, 10)
            )),
        ):
            with self.assertRaises(HTTPException) as raised:
                asyncio.run(generate_document_quiz(request))
        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn("8 of 10", raised.exception.detail)


if __name__ == "__main__":
    unittest.main()
