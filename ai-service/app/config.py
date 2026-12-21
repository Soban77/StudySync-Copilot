import math
import os
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

load_dotenv()


def parse_admin_emails(value: str | None) -> frozenset[str]:
    return frozenset(
        email.strip().lower()
        for email in (value or "").split(",")
        if email.strip()
    )


ADMIN_EMAILS = parse_admin_emails(os.getenv("ADMIN_EMAILS"))


def is_admin_email(email: str | None) -> bool:
    return bool(email and email.strip().lower() in ADMIN_EMAILS)


@dataclass(frozen=True)
class ModelPricing:
    provider: str
    model: str
    version: str
    effective_date: date
    input_usd_per_million: float
    output_usd_per_million: float


# Groq's published per-million-token rates as of 2026-12-22. Keep versions
# explicit so historical events retain the rate set used when they were logged.
LLM_PRICING: dict[tuple[str, str, str], ModelPricing] = {
    ("groq", "qwen/qwen3.8-27b", "groq-2026-12-22-v1"): ModelPricing(
        "groq", "qwen/qwen3.8-27b", "groq-2026-12-22-v1", date(2026, 12, 22), 0.80, 4.00,
    ),
    ("groq", "openai/gpt-oss-120b", "groq-2026-12-22-v1"): ModelPricing(
        "groq", "openai/gpt-oss-120b", "groq-2026-12-22-v1", date(2026, 12, 22), 0.33, 0.71,
    ),
    ("groq", "openai/gpt-oss-20b", "groq-2026-12-22-v1"): ModelPricing(
        "groq", "openai/gpt-oss-20b", "groq-2026-12-22-v1", date(2026, 12, 22), 0.17, 0.36,
    ),
}


def price_for(provider: str, model: str) -> ModelPricing | None:
    matches = [
        pricing for (priced_provider, priced_model, _), pricing in LLM_PRICING.items()
        if priced_provider == provider.lower() and priced_model == model
    ]
    return max(matches, key=lambda item: item.effective_date, default=None)


DEFAULT_LLM_STAGE_TOKEN_CAPS = {
    "router": 120,
    "fallback": 160,
    "query_rewriter": 512,
    "answer": 1400,
    "grader": 384,
    # Quiz generator's own default ceiling is 900; these wider outer caps allow
    # an explicit QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING override to take effect.
    "quiz_gen": 1200,
    "repair": 1200,
}


def parse_llm_stage_token_caps(value: str | None) -> dict[str, int]:
    result = dict(DEFAULT_LLM_STAGE_TOKEN_CAPS)
    if not value or not value.strip():
        return result
    try:
        supplied = json.loads(value)
    except json.JSONDecodeError as error:
        raise RuntimeError("LLM_STAGE_TOKEN_CAPS must be a JSON object of positive integer caps") from error
    if not isinstance(supplied, dict):
        raise RuntimeError("LLM_STAGE_TOKEN_CAPS must be a JSON object of positive integer caps")
    for stage, cap in supplied.items():
        if stage not in result or isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise RuntimeError("LLM_STAGE_TOKEN_CAPS contains an unknown stage or invalid token cap")
        result[stage] = cap
    return result


LLM_STAGE_TOKEN_CAPS = parse_llm_stage_token_caps(os.getenv("LLM_STAGE_TOKEN_CAPS"))


def stage_max_tokens(stage: str, requested: int) -> int:
    if stage not in LLM_STAGE_TOKEN_CAPS or requested < 1:
        raise RuntimeError(f"Invalid LLM stage/token request: {stage}")
    return min(requested, LLM_STAGE_TOKEN_CAPS[stage])


def parse_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise RuntimeError(f"{name} must be a boolean")


def resolve_qwen_api_key(groq_api_key: str, qwen_api_key: str | None) -> str:
    return qwen_api_key or groq_api_key


def resolve_model_id(value: str | None, default: str) -> str:
    return value.strip() if value and value.strip() else default


def normalize_qwen_base_url(base_url: str | None) -> str | None:
    if not base_url or not base_url.strip():
        return None

    parsed = urlsplit(base_url.strip())
    path = parsed.path.rstrip("/")
    path_lower = path.lower()
    for duplicate_suffix, suffix in (
        ("/openai/v1/openai/v1", "/openai/v1"),
        ("/openai/v1/v1", "/openai/v1"),
        ("/v1/v1", "/v1"),
    ):
        while path_lower.endswith(duplicate_suffix):
            path = path[: -len(duplicate_suffix)] + suffix
            path_lower = path.lower()

    if (
        (parsed.hostname or "").lower() == "api.groq.com"
        and path_lower in {"", "/openai/v1", "/v1"}
    ):
        return None

    return urlunsplit((
        parsed.scheme,
        parsed.netloc,
        path,
        parsed.query,
        parsed.fragment,
    ))


DEFAULT_RAG_MAX_DISTANCE = 0.70
DEFAULT_RAG_MIN_CHUNKS = 1
DEFAULT_RAG_MAX_CHUNKS = 5
DEFAULT_RAG_MAX_RELATIVE_L2_MARGIN = 0.095
DEFAULT_RAG_ENABLE_MMR = True
DEFAULT_RAG_MMR_LAMBDA = 0.75
DEFAULT_RAG_DEDUP_SIMILARITY_THRESHOLD = 0.90
DEFAULT_RAG_MAX_CHUNKS_PER_DOC = 3
DEFAULT_DOC_DUPLICATE_WARN_THRESHOLD = 0.75
DEFAULT_DOC_DUPLICATE_BLOCK_THRESHOLD = 0.92
DEFAULT_QWEN_EXPLAINER_MODEL = "qwen/qwen3.8-27b"
DEFAULT_QWEN_EXPLAINER_FALLBACK_MODEL = "openai/gpt-oss-20b"
DEFAULT_QWEN_EXPLAINER_MAX_TOKENS = 1400
DEFAULT_QWEN_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_QWEN_DIFFICULTY_JUDGE_MODEL = DEFAULT_QWEN_EXPLAINER_MODEL
DEFAULT_QWEN_CROSS_QUESTION_MODEL = DEFAULT_QWEN_EXPLAINER_MODEL
DEFAULT_QWEN_CROSS_QUESTION_EVALUATOR_MODEL = DEFAULT_QWEN_EXPLAINER_MODEL
DEFAULT_QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS = 384
DEFAULT_QWEN_CROSS_QUESTION_MAX_ATTEMPTS = 3
DEFAULT_QWEN_QUIZ_GENERATOR_MAX_TOKENS = 850
DEFAULT_QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING = 900
DEFAULT_ROOM_QUIZ_CONTEXT_MAX_CHARS = 24000
DEFAULT_QWEN_RECAP_SUMMARY_MAX_TOKENS = 300
SERVICE_API_KEY = os.getenv("AI_SERVICE_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
QWEN_API_KEY = resolve_qwen_api_key(
    GROQ_API_KEY,
    os.getenv("QWEN_API_KEY"),
)
INTENT_CLASSIFIER_ENABLED = parse_bool(
    os.getenv("INTENT_CLASSIFIER_ENABLED", "true"),
    "INTENT_CLASSIFIER_ENABLED",
)
QWEN_BASE_URL = normalize_qwen_base_url(
    os.getenv("QWEN_BASE_URL") or DEFAULT_QWEN_BASE_URL
)
QWEN_EXPLAINER_MODEL = resolve_model_id(
    os.getenv("QWEN_EXPLAINER_MODEL"),
    DEFAULT_QWEN_EXPLAINER_MODEL,
)
QWEN_EXPLAINER_FALLBACK_MODEL = os.getenv(
    "QWEN_EXPLAINER_FALLBACK_MODEL",
    DEFAULT_QWEN_EXPLAINER_FALLBACK_MODEL,
).strip()
QWEN_EXPLAINER_TIMEOUT_SECONDS = os.getenv("QWEN_EXPLAINER_TIMEOUT_SECONDS", "45")
QWEN_EXPLAINER_MAX_TOKENS = os.getenv(
    "QWEN_EXPLAINER_MAX_TOKENS",
    str(DEFAULT_QWEN_EXPLAINER_MAX_TOKENS),
)
QWEN_RECAP_SUMMARY_MAX_TOKENS = os.getenv(
    "QWEN_RECAP_SUMMARY_MAX_TOKENS",
    str(DEFAULT_QWEN_RECAP_SUMMARY_MAX_TOKENS),
)
QWEN_QUIZ_GENERATOR_MODEL = resolve_model_id(
    os.getenv("QWEN_QUIZ_GENERATOR_MODEL"),
    QWEN_EXPLAINER_MODEL,
)
QWEN_QUIZ_GENERATOR_TIMEOUT_SECONDS = os.getenv(
    "QWEN_QUIZ_GENERATOR_TIMEOUT_SECONDS",
    QWEN_EXPLAINER_TIMEOUT_SECONDS,
)
QWEN_QUIZ_GENERATOR_MAX_TOKENS = os.getenv(
    "QWEN_QUIZ_GENERATOR_MAX_TOKENS",
    str(DEFAULT_QWEN_QUIZ_GENERATOR_MAX_TOKENS),
)
QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING = os.getenv(
    "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING",
    str(DEFAULT_QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING),
)
ROOM_QUIZ_CONTEXT_MAX_CHARS = os.getenv(
    "ROOM_QUIZ_CONTEXT_MAX_CHARS",
    str(DEFAULT_ROOM_QUIZ_CONTEXT_MAX_CHARS),
)
QWEN_EXPLANATION_ENABLED = parse_bool(
    os.getenv("QWEN_EXPLANATION_ENABLED", "true"),
    "QWEN_EXPLANATION_ENABLED",
)
QWEN_TRIGGER_MODE = os.getenv("QWEN_TRIGGER_MODE", "auto_or_explicit")
QWEN_DIFFICULTY_JUDGE_ENABLED = parse_bool(
    os.getenv("QWEN_DIFFICULTY_JUDGE_ENABLED", "true"),
    "QWEN_DIFFICULTY_JUDGE_ENABLED",
)
QWEN_DIFFICULTY_JUDGE_MODEL = resolve_model_id(
    os.getenv("QWEN_DIFFICULTY_JUDGE_MODEL"),
    DEFAULT_QWEN_DIFFICULTY_JUDGE_MODEL,
)
QWEN_CROSS_QUESTION_MODEL = resolve_model_id(
    os.getenv("QWEN_CROSS_QUESTION_MODEL"),
    DEFAULT_QWEN_CROSS_QUESTION_MODEL,
)
QWEN_DIFFICULTY_JUDGE_TIMEOUT_SECONDS = os.getenv(
    "QWEN_DIFFICULTY_JUDGE_TIMEOUT_SECONDS",
    "5",
)
QWEN_DIFFICULTY_JUDGE_MAX_TOKENS = 16
QWEN_CROSS_QUESTION_EVALUATOR_MODEL = resolve_model_id(
    os.getenv("QWEN_CROSS_QUESTION_EVALUATOR_MODEL"),
    DEFAULT_QWEN_CROSS_QUESTION_EVALUATOR_MODEL,
)
QWEN_CROSS_QUESTION_EVALUATOR_TIMEOUT_SECONDS = os.getenv(
    "QWEN_CROSS_QUESTION_EVALUATOR_TIMEOUT_SECONDS",
    "20",
)
QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS = os.getenv(
    "QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS",
    str(DEFAULT_QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS),
)
QWEN_CROSS_QUESTION_GENERATION_TIMEOUT_SECONDS = os.getenv(
    "QWEN_CROSS_QUESTION_GENERATION_TIMEOUT_SECONDS",
    "12",
)
QWEN_CROSS_QUESTION_TTL_SECONDS = os.getenv(
    "QWEN_CROSS_QUESTION_TTL_SECONDS",
    "900",
)
QWEN_CROSS_QUESTION_MAX_ATTEMPTS = os.getenv(
    "QWEN_CROSS_QUESTION_MAX_ATTEMPTS",
    str(DEFAULT_QWEN_CROSS_QUESTION_MAX_ATTEMPTS),
)
DATABASE_URL = os.getenv("DATABASE_URL", "")
RAG_MAX_DISTANCE = os.getenv("RAG_MAX_DISTANCE", str(DEFAULT_RAG_MAX_DISTANCE))
RAG_MIN_CHUNKS = os.getenv("RAG_MIN_CHUNKS", str(DEFAULT_RAG_MIN_CHUNKS))
RAG_MAX_CHUNKS = os.getenv("RAG_MAX_CHUNKS", str(DEFAULT_RAG_MAX_CHUNKS))
RAG_MAX_RELATIVE_L2_MARGIN = os.getenv(
    "RAG_MAX_RELATIVE_L2_MARGIN",
    str(DEFAULT_RAG_MAX_RELATIVE_L2_MARGIN),
)
RAG_ENABLE_MMR = parse_bool(os.getenv("RAG_ENABLE_MMR", "true"), "RAG_ENABLE_MMR")
RAG_MMR_LAMBDA = os.getenv("RAG_MMR_LAMBDA", str(DEFAULT_RAG_MMR_LAMBDA))
RAG_DEDUP_SIMILARITY_THRESHOLD = os.getenv("RAG_DEDUP_SIMILARITY_THRESHOLD", str(DEFAULT_RAG_DEDUP_SIMILARITY_THRESHOLD))
RAG_MAX_CHUNKS_PER_DOC = os.getenv("RAG_MAX_CHUNKS_PER_DOC", str(DEFAULT_RAG_MAX_CHUNKS_PER_DOC))
DOC_DUPLICATE_WARN_THRESHOLD = os.getenv("DOC_DUPLICATE_WARN_THRESHOLD", str(DEFAULT_DOC_DUPLICATE_WARN_THRESHOLD))
DOC_DUPLICATE_BLOCK_THRESHOLD = os.getenv("DOC_DUPLICATE_BLOCK_THRESHOLD", str(DEFAULT_DOC_DUPLICATE_BLOCK_THRESHOLD))
CHROMA_DIRECTORY = Path(os.getenv("CHROMA_DIRECTORY", "./chroma_data"))


def parse_rag_max_distance(value: str) -> float:
    try:
        distance = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError("RAG_MAX_DISTANCE must be a finite, non-negative number") from error
    if not math.isfinite(distance) or distance < 0:
        raise RuntimeError("RAG_MAX_DISTANCE must be a finite, non-negative number")
    return distance


def parse_rag_max_relative_l2_margin(value: str) -> float:
    try:
        margin = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            "RAG_MAX_RELATIVE_L2_MARGIN must be a finite, non-negative number"
        ) from error
    if not math.isfinite(margin) or margin < 0:
        raise RuntimeError(
            "RAG_MAX_RELATIVE_L2_MARGIN must be a finite, non-negative number"
        )
    return margin


def parse_positive_timeout(
    value: str,
    name: str = "QWEN_EXPLAINER_TIMEOUT_SECONDS",
) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"{name} must be a finite, positive number"
        ) from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise RuntimeError(
            f"{name} must be a finite, positive number"
        )
    return timeout


def parse_positive_integer(value: str, name: str) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f"{name} must be a positive integer") from error
    if result < 1:
        raise RuntimeError(f"{name} must be a positive integer")
    return result


def parse_rag_max_chunks(value: str) -> int:
    try:
        chunk_count = int(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError("RAG_MAX_CHUNKS must be a positive integer") from error
    if chunk_count < 1:
        raise RuntimeError("RAG_MAX_CHUNKS must be a positive integer")
    return chunk_count


def parse_rag_min_chunks(value: str) -> int:
    try:
        chunk_count = int(value)
    except (TypeError, ValueError) as error:
        raise RuntimeError("RAG_MIN_CHUNKS must be a positive integer") from error
    if chunk_count < 1:
        raise RuntimeError("RAG_MIN_CHUNKS must be a positive integer")
    return chunk_count


def validate_configuration() -> None:
    if not DATABASE_URL:
        raise RuntimeError(
            "DATABASE_URL must be a valid PostgreSQL URL for conversation memory hydration"
        )
    try:
        parsed_database_url = urlsplit(DATABASE_URL)
        port = parsed_database_url.port
    except ValueError as error:
        raise RuntimeError(
            "DATABASE_URL must be a valid PostgreSQL URL for conversation memory hydration"
        ) from error
    if (
        parsed_database_url.scheme not in {"postgres", "postgresql"}
        or not parsed_database_url.hostname
        or parsed_database_url.path in {"", "/"}
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise RuntimeError(
            "DATABASE_URL must be a valid PostgreSQL URL for conversation memory hydration"
        )
    parse_rag_max_distance(RAG_MAX_DISTANCE)
    parse_rag_max_relative_l2_margin(RAG_MAX_RELATIVE_L2_MARGIN)
    for value, name in (
        (RAG_MMR_LAMBDA, "RAG_MMR_LAMBDA"),
        (RAG_DEDUP_SIMILARITY_THRESHOLD, "RAG_DEDUP_SIMILARITY_THRESHOLD"),
        (DOC_DUPLICATE_WARN_THRESHOLD, "DOC_DUPLICATE_WARN_THRESHOLD"),
        (DOC_DUPLICATE_BLOCK_THRESHOLD, "DOC_DUPLICATE_BLOCK_THRESHOLD"),
    ):
        try:
            number = float(value)
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"{name} must be between 0 and 1") from error
        if not math.isfinite(number) or not 0 <= number <= 1:
            raise RuntimeError(f"{name} must be between 0 and 1")
    parse_positive_integer(RAG_MAX_CHUNKS_PER_DOC, "RAG_MAX_CHUNKS_PER_DOC")
    if float(DOC_DUPLICATE_BLOCK_THRESHOLD) < float(DOC_DUPLICATE_WARN_THRESHOLD):
        raise RuntimeError("DOC_DUPLICATE_BLOCK_THRESHOLD must be >= DOC_DUPLICATE_WARN_THRESHOLD")
    parse_positive_timeout(QWEN_EXPLAINER_TIMEOUT_SECONDS)
    parse_positive_integer(
        QWEN_EXPLAINER_MAX_TOKENS,
        "QWEN_EXPLAINER_MAX_TOKENS",
    )
    recap_tokens = parse_positive_integer(
        QWEN_RECAP_SUMMARY_MAX_TOKENS,
        "QWEN_RECAP_SUMMARY_MAX_TOKENS",
    )
    if recap_tokens > 350:
        raise RuntimeError("QWEN_RECAP_SUMMARY_MAX_TOKENS must be <= 350")
    parse_positive_timeout(
        QWEN_QUIZ_GENERATOR_TIMEOUT_SECONDS,
        "QWEN_QUIZ_GENERATOR_TIMEOUT_SECONDS",
    )
    parse_positive_integer(
        QWEN_QUIZ_GENERATOR_MAX_TOKENS,
        "QWEN_QUIZ_GENERATOR_MAX_TOKENS",
    )
    parse_positive_integer(
        QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING,
        "QWEN_QUIZ_GENERATOR_MAX_TOKENS_CEILING",
    )
    parse_positive_integer(ROOM_QUIZ_CONTEXT_MAX_CHARS, "ROOM_QUIZ_CONTEXT_MAX_CHARS")
    parse_positive_timeout(
        QWEN_DIFFICULTY_JUDGE_TIMEOUT_SECONDS,
        "QWEN_DIFFICULTY_JUDGE_TIMEOUT_SECONDS",
    )
    parse_positive_timeout(
        QWEN_CROSS_QUESTION_EVALUATOR_TIMEOUT_SECONDS,
        "QWEN_CROSS_QUESTION_EVALUATOR_TIMEOUT_SECONDS",
    )
    parse_positive_integer(
        QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS,
        "QWEN_CROSS_QUESTION_EVALUATOR_MAX_TOKENS",
    )
    parse_positive_timeout(
        QWEN_CROSS_QUESTION_GENERATION_TIMEOUT_SECONDS,
        "QWEN_CROSS_QUESTION_GENERATION_TIMEOUT_SECONDS",
    )
    parse_positive_timeout(
        QWEN_CROSS_QUESTION_TTL_SECONDS,
        "QWEN_CROSS_QUESTION_TTL_SECONDS",
    )
    parse_positive_integer(
        QWEN_CROSS_QUESTION_MAX_ATTEMPTS,
        "QWEN_CROSS_QUESTION_MAX_ATTEMPTS",
    )
    if QWEN_TRIGGER_MODE not in {"auto_or_explicit", "explicit_only"}:
        raise RuntimeError(
            "QWEN_TRIGGER_MODE must be 'auto_or_explicit' or 'explicit_only'"
        )
    min_chunks = parse_rag_min_chunks(RAG_MIN_CHUNKS)
    max_chunks = parse_rag_max_chunks(RAG_MAX_CHUNKS)
    if min_chunks > max_chunks:
        raise RuntimeError("RAG_MIN_CHUNKS cannot exceed RAG_MAX_CHUNKS")
    if len(SERVICE_API_KEY) < 16:
        raise RuntimeError("AI_SERVICE_API_KEY must be configured with at least 16 characters")
