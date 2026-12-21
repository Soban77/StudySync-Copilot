import asyncio
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch

from app import quiz_generator
from app.config import (
    DEFAULT_QWEN_QUIZ_GENERATOR_MAX_TOKENS,
    DEFAULT_QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING,
)
from app.quiz_generator import (
    QuizGenerationRateLimitError,
    QuizQuestionCountError,
    QuizContext,
    generate_quiz,
)


def valid_quiz_json() -> str:
    return json.dumps({
        "mode": "followup",
        "difficulty": "followup",
        "questions": [{
            "question": "What does a mutex protect?",
            "options": ["Shared state", "File names", "CPU speed", "Network routes"],
            "correct_option": "A",
            "explanation": "A mutex controls access to shared state.",
        }],
    })


def context() -> QuizContext:
    return QuizContext(
        mode="followup",
        difficulty="followup",
        requested_question_count=1,
        passages=["A mutex controls access to shared state."],
    )


def general_quiz_json(count: int) -> str:
    return json.dumps({
        "mode": "general",
        "difficulty": "medium",
        "questions": [{
            "question": f"Question {index}?",
            "options": [f"Option {index}-{letter}" for letter in "ABCD"],
            "correct_option": "A",
            "explanation": "A concise grounded explanation.",
        } for index in range(count)],
    })


class QuizTokenBudgetTests(unittest.TestCase):
    def run_async(self, coroutine):
        return asyncio.run(coroutine)

    def test_configured_token_target_is_capped_and_ceiling_can_be_overridden(self) -> None:
        async def scenario(ceiling: str, expected_budget: int) -> None:
            budgets: list[int] = []
            model = SimpleNamespace(ainvoke=AsyncMock(
                return_value=SimpleNamespace(content=valid_quiz_json())
            ))
            fake_module = ModuleType("langchain_groq")
            fake_module.ChatGroq = lambda **kwargs: (
                budgets.append(kwargs["max_tokens"]) or model
            )
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "2600"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", ceiling),
            ):
                await generate_quiz(context())
            self.assertEqual(budgets, [expected_budget])

        self.run_async(scenario("900", 900))
        self.run_async(scenario("1200", 1200))

    def test_default_token_target_and_ceiling_are_safe(self) -> None:
        self.assertEqual(DEFAULT_QWEN_QUIZ_GENERATOR_MAX_TOKENS, 850)
        self.assertEqual(DEFAULT_QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING, 900)

    def test_rate_limit_retries_once_with_half_the_token_budget(self) -> None:
        class RateLimitError(Exception):
            status_code = 429

        async def scenario() -> None:
            budgets: list[int] = []
            models = [
                SimpleNamespace(ainvoke=AsyncMock(side_effect=RateLimitError("OTP limit"))),
                SimpleNamespace(ainvoke=AsyncMock(
                    return_value=SimpleNamespace(content=valid_quiz_json())
                )),
            ]
            fake_module = ModuleType("langchain_groq")

            def make_model(**kwargs):
                budgets.append(kwargs["max_tokens"])
                return models.pop(0)

            fake_module.ChatGroq = make_model
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "850"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", "900"),
            ):
                quiz = await generate_quiz(context())
            self.assertEqual(len(quiz.questions), 1)
            self.assertEqual(budgets, [850, 425])

        self.run_async(scenario())

    def test_repeated_rate_limit_raises_a_clear_generation_error(self) -> None:
        class RateLimitError(Exception):
            status_code = 429

        async def scenario() -> None:
            fake_module = ModuleType("langchain_groq")
            fake_module.ChatGroq = lambda **_kwargs: SimpleNamespace(
                ainvoke=AsyncMock(side_effect=RateLimitError("OTP limit"))
            )
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "850"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", "900"),
                self.assertRaises(QuizGenerationRateLimitError) as raised,
            ):
                await generate_quiz(context())
            self.assertIn("rate-limited", str(raised.exception))

        self.run_async(scenario())

    def test_prompts_keep_quiz_items_short(self) -> None:
        self.assertIn("options short", quiz_generator.FOLLOWUP_SYSTEM_PROMPT)
        self.assertIn("explanations to one sentence", quiz_generator.GENERAL_SYSTEM_PROMPT)

    def test_truncated_json_gets_one_strict_repair_retry(self) -> None:
        async def scenario() -> None:
            budgets: list[int] = []
            prompts: list[str] = []
            responses = [
                SimpleNamespace(
                    content=valid_quiz_json()[:-14],
                    response_metadata={"finish_reason": "length"},
                ),
                SimpleNamespace(
                    content="```json\n" + valid_quiz_json() + "\n```",
                    response_metadata={"finish_reason": "stop"},
                ),
            ]
            fake_module = ModuleType("langchain_groq")

            def make_model(**kwargs):
                budgets.append(kwargs["max_tokens"])
                return SimpleNamespace(ainvoke=AsyncMock(
                    side_effect=lambda prompt: prompts.append(prompt) or responses.pop(0)
                ))

            fake_module.ChatGroq = make_model
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "850"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", "900"),
                self.assertLogs("app.quiz_generator", level="WARNING") as logs,
            ):
                result = await generate_quiz(context())

            self.assertEqual(len(result.questions), 1)
            self.assertEqual(budgets, [850, 900])
            self.assertIn("REPAIR INSTRUCTION", prompts[1])
            self.assertIn("finish_reason='length'", logs.output[0])
            self.assertIn("output_length=", logs.output[0])
            self.assertIn("tail=", logs.output[0])

        self.run_async(scenario())

    def test_invalid_truncated_json_raises_the_standard_error_after_one_retry(self) -> None:
        async def scenario() -> None:
            calls = 0
            fake_module = ModuleType("langchain_groq")

            def make_model(**_kwargs):
                nonlocal calls
                calls += 1
                return SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(
                    content='{"mode":"followup","questions":[',
                    response_metadata={"finish_reason": "length"},
                )))

            fake_module.ChatGroq = make_model
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "850"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", "900"),
                self.assertLogs("app.quiz_generator", level="WARNING") as logs,
            ):
                with self.assertRaisesRegex(ValueError, "^Quiz generator returned invalid JSON$"):
                    await generate_quiz(context())
            self.assertEqual(calls, 2)
            self.assertTrue(any("quiz_json_decode_failed" in entry for entry in logs.output))

        self.run_async(scenario())

    def test_empty_json_repair_response_backoffs_and_retries_at_token_ceiling(self) -> None:
        async def scenario() -> None:
            budgets: list[int] = []
            prompts: list[str] = []
            responses = [
                SimpleNamespace(
                    content=valid_quiz_json()[:-14],
                    response_metadata={"finish_reason": "length"},
                ),
                SimpleNamespace(
                    content="  \n",
                    response_metadata={
                        "finish_reason": "length",
                        "token_usage": {
                            "prompt_tokens": 230,
                            "completion_tokens": 0,
                            "completion_tokens_details": {"reasoning_tokens": 0},
                        },
                    },
                ),
                SimpleNamespace(
                    content=valid_quiz_json(),
                    response_metadata={"finish_reason": "stop"},
                ),
            ]
            fake_module = ModuleType("langchain_groq")

            def make_model(**kwargs):
                budgets.append(kwargs["max_tokens"])
                return SimpleNamespace(ainvoke=AsyncMock(
                    side_effect=lambda prompt: prompts.append(prompt) or responses.pop(0)
                ))

            fake_module.ChatGroq = make_model
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "850"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", "1000"),
                patch("app.quiz_generator.asyncio.sleep", new=AsyncMock()) as sleep,
                self.assertLogs("app.quiz_generator", level="WARNING") as logs,
            ):
                quiz = await generate_quiz(context())

            self.assertEqual(len(quiz.questions), 1)
            self.assertEqual(budgets, [850, 935, 1000])
            self.assertIn("previous repair response was empty", prompts[2])
            sleep.assert_awaited_once_with(0.15)
            repair_log = next(line for line in logs.output if "quiz_json_repair_call_failed" in line)
            self.assertIn("exc_type=EmptyQuizRepairResponseError", repair_log)
            self.assertIn("model=", repair_log)
            self.assertIn("finish_reason='length'", repair_log)
            self.assertIn("prompt_tokens", repair_log)
            self.assertIn("completion_tokens", repair_log)
            self.assertIn("reasoning_tokens", repair_log)
            self.assertIn("err=EmptyQuizRepairResponseError", repair_log)

        self.run_async(scenario())

    def test_valid_quiz_is_returned_without_attempting_repair(self) -> None:
        async def scenario() -> None:
            model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content=valid_quiz_json())))
            fake_module = ModuleType("langchain_groq")
            budgets: list[int] = []
            fake_module.ChatGroq = lambda **kwargs: budgets.append(kwargs["max_tokens"]) or model
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "850"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", "900"),
            ):
                quiz = await generate_quiz(context())
            self.assertEqual(len(quiz.questions), 1)
            self.assertEqual(budgets, [850])
            model.ainvoke.assert_awaited_once()

        self.run_async(scenario())

    def test_schema_validation_failure_has_a_distinct_log_event(self) -> None:
        async def scenario() -> None:
            invalid_schema = json.dumps({"mode": "followup", "difficulty": "followup", "questions": [{}]})
            fake_module = ModuleType("langchain_groq")
            fake_module.ChatGroq = lambda **_kwargs: SimpleNamespace(
                ainvoke=AsyncMock(return_value=SimpleNamespace(
                    content=invalid_schema,
                    response_metadata={"finish_reason": "stop"},
                ))
            )
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "850"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", "900"),
                self.assertLogs("app.quiz_generator", level="WARNING") as logs,
            ):
                with self.assertRaisesRegex(ValueError, "^Quiz generator returned invalid JSON$"):
                    await generate_quiz(context())
            self.assertEqual(len(logs.output), 2)
            self.assertTrue(all("quiz_schema_validation_failed" in entry for entry in logs.output))

        self.run_async(scenario())

    def test_general_quiz_fills_reported_deficit_with_one_bounded_retry(self) -> None:
        async def scenario() -> None:
            prompts: list[str] = []
            budgets: list[int] = []
            responses = [
                SimpleNamespace(
                    content=general_quiz_json(9),
                    response_metadata={"finish_reason": "length"},
                ),
                SimpleNamespace(
                    content=json.dumps({"questions": [{
                        "question": "Question 10?",
                        "options": ["last A", "last B", "last C", "last D"],
                        "correct_option": "A",
                        "explanation": "The final answer is supported by the passage.",
                    }]}),
                    response_metadata={"finish_reason": "stop"},
                ),
            ]
            fake_module = ModuleType("langchain_groq")

            def make_model(**kwargs):
                budgets.append(kwargs["max_tokens"])
                return SimpleNamespace(ainvoke=AsyncMock(
                    side_effect=lambda prompt: prompts.append(prompt) or responses.pop(0)
                ))

            fake_module.ChatGroq = make_model
            general_context = QuizContext(
                mode="general", difficulty="medium", passages=["Course passage"],
            )
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "850"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", "900"),
                self.assertLogs("app.quiz_generator", level="WARNING") as logs,
            ):
                quiz = await generate_quiz(general_context)

            self.assertEqual(len(quiz.questions), 10)
            self.assertEqual(quiz.questions[-1].question, "Question 10?")
            self.assertEqual(budgets, [850, 900])
            self.assertIn('"returned_question_count":9', prompts[1])
            self.assertIn('"missing_question_count":1', prompts[1])
            self.assertIn("exactly 1 additional questions", prompts[1])
            self.assertTrue(any("quiz_question_count_mismatch" in entry for entry in logs.output))

        self.run_async(scenario())

    def test_general_quiz_surfaces_count_mismatch_after_one_incomplete_completion(self) -> None:
        async def scenario() -> None:
            fake_module = ModuleType("langchain_groq")
            responses = [
                SimpleNamespace(content=general_quiz_json(8), response_metadata={"finish_reason": "stop"}),
                SimpleNamespace(content=json.dumps({"questions": [{
                    "question": "Question 9?",
                    "options": ["a", "b", "c", "d"],
                    "correct_option": "A",
                    "explanation": "Grounded explanation.",
                }]}), response_metadata={"finish_reason": "stop"}),
            ]
            fake_module.ChatGroq = lambda **_kwargs: SimpleNamespace(
                ainvoke=AsyncMock(side_effect=lambda _prompt: responses.pop(0))
            )
            general_context = QuizContext(
                mode="general", difficulty="medium", passages=["Course passage"],
            )
            with (
                patch.dict(sys.modules, {"langchain_groq": fake_module}),
                patch.object(quiz_generator, "QWEN_API_KEY", "test-key"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS", "850"),
                patch.object(quiz_generator, "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING", "900"),
                self.assertLogs("app.quiz_generator", level="WARNING"),
            ):
                with self.assertRaises(QuizQuestionCountError) as raised:
                    await generate_quiz(general_context)
            self.assertEqual(raised.exception.received_count, 9)
            self.assertEqual(raised.exception.missing_count, 1)

        self.run_async(scenario())


if __name__ == "__main__":
    unittest.main()
