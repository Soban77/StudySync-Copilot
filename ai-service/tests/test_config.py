import unittest
from unittest.mock import patch

from app import config


class ConfigurationTests(unittest.TestCase):
    def test_qwen_uses_groq_credentials_unless_overridden(self) -> None:
        self.assertEqual(config.resolve_qwen_api_key("groq-key", None), "groq-key")
        self.assertEqual(config.resolve_qwen_api_key("groq-key", ""), "groq-key")
        self.assertEqual(
            config.resolve_qwen_api_key("groq-key", "qwen-override"),
            "qwen-override",
        )
        self.assertEqual(config.DEFAULT_QWEN_EXPLAINER_MODEL, "qwen/qwen3.8-27b")
        self.assertEqual(config.DEFAULT_QWEN_EXPLAINER_MAX_TOKENS, 1400)
        self.assertEqual(
            config.parse_positive_integer(
                str(config.DEFAULT_QWEN_EXPLAINER_MAX_TOKENS),
                "QWEN_EXPLAINER_MAX_TOKENS",
            ),
            1400,
        )
        self.assertEqual(
            config.DEFAULT_QWEN_DIFFICULTY_JUDGE_MODEL,
            "qwen/qwen3.8-27b",
        )
        self.assertEqual(
            config.DEFAULT_QWEN_CROSS_QUESTION_MODEL,
            "qwen/qwen3.8-27b",
        )
        self.assertEqual(config.QWEN_DIFFICULTY_JUDGE_MAX_TOKENS, 16)
        self.assertEqual(
            config.DEFAULT_QWEN_CROSS_QUESTION_EVALUATOR_MODEL,
            "qwen/qwen3.8-27b",
        )
        self.assertEqual(
            config.DEFAULT_QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS,
            384,
        )
        self.assertEqual(
            config.parse_positive_timeout(
                "20",
                "QWEN_CROSS_QUESTION_EVALUATOR_TIMEOUT_SECONDS",
            ),
            20.0,
        )
        self.assertEqual(
            config.parse_positive_integer(
                "256",
                "QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS",
            ),
            256,
        )
        self.assertEqual(
            config.parse_positive_timeout(
                "12",
                "QWEN_CROSS_QUESTION_GENERATION_TIMEOUT_SECONDS",
            ),
            12.0,
        )
        self.assertGreater(
            config.parse_positive_timeout(config.QWEN_DIFFICULTY_JUDGE_TIMEOUT_SECONDS),
            0,
        )

    def test_model_id_overrides_are_trimmed_and_empty_values_use_defaults(self) -> None:
        self.assertEqual(
            config.resolve_model_id("  custom/groq-model  ", "qwen/qwen3.8-27b"),
            "custom/groq-model",
        )
        for value in (None, "", "   "):
            with self.subTest(value=value):
                self.assertEqual(
                    config.resolve_model_id(value, "qwen/qwen3.8-27b"),
                    "qwen/qwen3.8-27b",
                )

    def test_qwen_base_url_normalizes_groq_and_duplicate_version_suffixes(self) -> None:
        for base_url in (
            "https://api.groq.com/openai/v1",
            "https://api.groq.com/openai/v1/openai/v1",
            "https://api.groq.com/openai/v1/v1",
            "https://api.groq.com/v1/v1",
        ):
            with self.subTest(base_url=base_url):
                self.assertIsNone(config.normalize_qwen_base_url(base_url))

        self.assertEqual(
            config.normalize_qwen_base_url("https://example.com/v1/v1"),
            "https://example.com/v1",
        )

    def test_cross_question_lifecycle_settings_are_positive(self) -> None:
        self.assertEqual(config.DEFAULT_QWEN_CROSS_QUESTION_MAX_ATTEMPTS, 3)
        self.assertGreater(
            config.parse_positive_timeout(config.QWEN_CROSS_QUESTION_TTL_SECONDS),
            0,
        )
        self.assertGreaterEqual(
            config.parse_positive_integer(
                config.QWEN_CROSS_QUESTION_MAX_ATTEMPTS,
                "QWEN_CROSS_QUESTION_MAX_ATTEMPTS",
            ),
            1,
        )
        with self.assertRaisesRegex(RuntimeError, "QWEN_CROSS_QUESTION_MAX_ATTEMPTS"):
            config.parse_positive_integer("0", "QWEN_CROSS_QUESTION_MAX_ATTEMPTS")

    def test_valid_chunk_limit_must_be_positive_integer(self) -> None:
        for value in ("0", "-1", "not-an-int"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "RAG_MAX_CHUNKS"):
                    config.parse_rag_max_chunks(value)
        self.assertEqual(config.parse_rag_max_chunks("3"), 3)
    def test_missing_database_url_fails_with_descriptive_error(self) -> None:
        with (
            patch.object(config, "DATABASE_URL", ""),
            patch.object(config, "SERVICE_API_KEY", "x" * 16),
        ):
            with self.assertRaisesRegex(RuntimeError, "DATABASE_URL.*PostgreSQL URL"):
                config.validate_configuration()

    def test_malformed_database_url_fails_with_descriptive_error(self) -> None:
        with (
            patch.object(config, "DATABASE_URL", "mysql://localhost/study"),
            patch.object(config, "SERVICE_API_KEY", "x" * 16),
        ):
            with self.assertRaisesRegex(RuntimeError, "DATABASE_URL.*PostgreSQL URL"):
                config.validate_configuration()

    def test_retrieval_distance_must_be_finite_and_non_negative(self) -> None:
        for value in ("not-a-number", "nan", "inf", "-0.1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "RAG_MAX_DISTANCE"):
                    config.parse_rag_max_distance(value)

    def test_relative_l2_margin_must_be_finite_and_non_negative(self) -> None:
        for value in ("not-a-number", "nan", "inf", "-0.1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "RAG_MAX_RELATIVE_L2_MARGIN"):
                    config.parse_rag_max_relative_l2_margin(value)
        self.assertEqual(config.parse_rag_max_relative_l2_margin("0.095"), 0.095)

    def test_qwen_timeout_must_be_finite_and_positive(self) -> None:
        for value in ("not-a-number", "nan", "inf", "0", "-1"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "QWEN_EXPLAINER_TIMEOUT_SECONDS"):
                    config.parse_positive_timeout(value)
        self.assertEqual(config.parse_positive_timeout("45"), 45.0)

    def test_qwen_explanation_token_limit_must_be_positive(self) -> None:
        for value in ("0", "-1", "invalid"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "QWEN_EXPLAINER_MAX_TOKENS"):
                    config.parse_positive_integer(value, "QWEN_EXPLAINER_MAX_TOKENS")

    def test_cross_question_evaluator_limits_must_be_positive(self) -> None:
        with self.assertRaisesRegex(
            RuntimeError,
            "QWEN_CROSS_QUESTION_EVALUATOR_TIMEOUT_SECONDS",
        ):
            config.parse_positive_timeout(
                "0",
                "QWEN_CROSS_QUESTION_EVALUATOR_TIMEOUT_SECONDS",
            )
        with self.assertRaisesRegex(
            RuntimeError,
            "QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS",
        ):
            config.parse_positive_integer(
                "0",
                "QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS",
            )
        with self.assertRaisesRegex(
            RuntimeError,
            "QWEN_CROSS_QUESTION_GENERATION_TIMEOUT_SECONDS",
        ):
            config.parse_positive_timeout(
                "0",
                "QWEN_CROSS_QUESTION_GENERATION_TIMEOUT_SECONDS",
            )

    def test_chunk_bounds_require_positive_values_and_order(self) -> None:
        for value in ("0", "-1", "invalid"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(RuntimeError, "RAG_(MIN|MAX)_CHUNKS"):
                    if value == "invalid":
                        config.parse_rag_max_chunks(value)
                    else:
                        config.parse_rag_min_chunks(value)
        with (
            patch.object(
                config,
                "DATABASE_URL",
                "postgresql://study:study@localhost:5432/study",
            ),
            patch.object(config, "SERVICE_API_KEY", "x" * 16),
            patch.object(config, "RAG_MIN_CHUNKS", "5"),
            patch.object(config, "RAG_MAX_CHUNKS", "3"),
        ):
            with self.assertRaisesRegex(RuntimeError, "cannot exceed"):
                config.validate_configuration()

    def test_valid_configuration_accepts_postgresql_url(self) -> None:
        with (
            patch.object(
                config,
                "DATABASE_URL",
                "postgresql://study:study@localhost:5432/study_copilot",
            ),
            patch.object(config, "SERVICE_API_KEY", "x" * 16),
        ):
            config.validate_configuration()


if __name__ == "__main__":
    unittest.main()
