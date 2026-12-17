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
from app.quiz_generator import QuizGenerationRateLimitError, QuizContext, generate_quiz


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


if __name__ == "__main__":
    unittest.main()
