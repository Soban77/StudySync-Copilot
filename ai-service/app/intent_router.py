"""Small deterministic intent classifier for room conversation turns."""

import asyncio
import logging
import re
from datetime import datetime
from typing import Any

Intent = str
logger = logging.getLogger(__name__)

# Routing policy is descriptive and enforced by the deterministic pending-check
# handler: no intent except check_answer is allowed to call the grader.
ACTIVE_CHECK_POLICY = {
    "check_answer": "grade_and_mutate_attempt",
    "check_concession": "hint_without_mutation",
    "reveal_answer": "reveal_and_close_without_mutation",
    "request_extra_detail": "elaborate_without_mutation",
    "acknowledged_understood": "resolve_without_mutation",
    "override_check": "explicitly_leave_check_route",
    "new_query": "keep_check_state_unmodified",
    "out_of_context": "keep_check_state_unmodified",
    "greeting": "no_mutation",
}

_UNDERSTOOD_RE = re.compile(
    r"\b(?:i\s+(?:have\s+)?understood(?:\s+(?:the\s+)?(?:concept|idea|topic))?|"
    r"(?:okay|ok|alright|all\s+right)[,\s]+(?:i\s+)?understood|"
    r"(?:okay|ok|alright|all\s+right)[,\s]+got\s+it|"
    r"got\s+it|i\s+get\s+it|that\s+makes\s+sense|it\s+makes\s+sense|"
    r"makes\s+sense\s+now|i\s+understand(?:\s+now)?|understood\s+now)\b",
    re.IGNORECASE,
)
_CLARIFICATION_RE = re.compile(
    r"\b(?:explain\s+(?:it|this|that)?\s*(?:again|more|simply|in\s+simple\s+terms)|"
    r"simpler|more\s+simply|re-?explain|clarify|clarification|"
    r"give\s+(?:me\s+)?(?:an?\s+)?example|another\s+example|"
    r"show\s+(?:me\s+)?(?:an?\s+)?example|break\s+(?:it|this|that)?\s*down|"
    r"can\s+you\s+(?:explain|show|give)|could\s+you\s+(?:explain|show|give))\b",
    re.IGNORECASE,
)
_CHECK_HINT_RE = re.compile(
    r"\b(?:give me (?:a )?hint|hint|rephrase the question|reword the question|"
    r"explain (?:the|this) code under heading|help me answer|explain in detail|"
    r"give (?:me )?(?:the )?answer|answer how|help me understand|"
    r"step by step|more examples?|why)\b",
    re.IGNORECASE,
)
_ELABORATION_FOLLOWUP_RE = re.compile(
    r"\b(?:in (?:more )?detail|step by step|more examples?|explain(?:\s+(?:it|this|that))?\s+in (?:more )?detail|"
    r"walk me through|elaborate|the (?:above|previous|prior) concept|"
    r"that concept above|the concept above)\b",
    re.IGNORECASE,
)
_QUIZ_RE = re.compile(r"\b(?:quiz|test\s+me|practice\s+questions?)\b", re.IGNORECASE)
_DOCUMENT_QUIZ_RE = re.compile(
    r"\b(?:"
    r"(?:the\s+)?(?:whole|entire|full|all)\s+(?:(?:uploaded|attached)\s+)?(?:pdfs?|documents?|room|course\s+material)|"
    r"(?:pdf|document|room)\s+(?:as\s+)?(?:a\s+)?whole|"
    r"quiz\s+(?:for|on|about)\s+(?:the\s+)?(?:pdf|document|room)(?:\b|$)|"
    r"quiz\s+(?:for|on|about)\s+(?:the\s+)?(?:whole|entire|full)\s+(?:pdf|document|room)"
    r")\b",
    re.IGNORECASE,
)
_SOCIAL_ACK_RE = re.compile(
    r"^\s*(?:thanks?(?:\s+you)?|thank\s+you|ok(?:ay)?|sure|great|cool|nice|"
    r"sounds\s+good|perfect|awesome|gotcha)[.!\s]*$",
    re.IGNORECASE,
)
_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey)(?:\s*[,!.?]?\s*(?:how\s+are\s+you(?:\s+doing)?|how's\s+it\s+going|what's\s+up))?[.!?\s]*$",
    re.IGNORECASE,
)
_QUESTION_RE = re.compile(r"^\s*(?:what|why|how|when|where|who|which|can|could|would|please)\b|\?", re.I)
_CLARIFICATION_FILLER_RE = re.compile(
    r"\b(?:can|could|you|please|explain|it|this|that|again|more|simply|simple|terms|give|me|an|a|another|example|show|break|down|clarify|clarification)\b",
    re.I,
)
_TOPIC_STOP_WORDS = {
    "about", "and", "are", "between", "does", "for", "from", "how", "into", "is", "it",
    "the", "this", "that", "what", "when", "where", "which", "who", "why", "with",
}
_CHECK_CONCESSION_RE = re.compile(
    r"\b(?:idk|(?:i\s+)?don['’]?t\s+know|(?:i\s+)?do\s+not\s+know|no\s+idea|not\s+sure)\b",
    re.IGNORECASE,
)
_REVEAL_ANSWER_RE = re.compile(
    r"\b(?:"
    r"(?:i\s+)?(?:don['’]?t\s+know|do\s+not\s+know)[\s,;]*(?:but\s+)?(?:what(?:'s|\s+is)\s+)?(?:the\s+)?answer|"
    r"just\s+tell\s+me\b|"
    r"tell\s+me\s+(?:the\s+)?answer|"
    r"give\s+(?:me\s+(?:the\s+)?|the\s+)answer|"
    r"i\s+give\s+up|"
    r"what(?:'s|\s+is)\s+the\s+answer"
    r")\b",
    re.IGNORECASE,
)
_CONFUSION_RE = re.compile(r"\b(?:can't|cannot|can not|don't|do not) understand\b", re.I)
_CHECK_OVERRIDE_RE = re.compile(r"\b(?:ignore|skip|forget)\s+(?:the\s+)?check\b", re.IGNORECASE)
_EMOJI_ACK_RE = re.compile(r"^\s*(?:🙏|👍|👌|😊|🙂|😅|❤️|❤|🙌|✅)+\s*$")


def classify_message_intent(
    message: str,
    *,
    has_active_check: bool = False,
    recent_room_messages: list[dict[str, Any]] | None = None,
) -> tuple[Intent, int | None]:
    """Classify a user message before RAG or out-of-context checks."""
    text = message.strip()
    has_prior_explanation = latest_substantive_explanation(recent_room_messages) is not None
    has_turn_context = has_active_check or has_prior_explanation
    if has_active_check and _REVEAL_ANSWER_RE.search(text):
        return "reveal_answer", None
    if has_active_check and _CHECK_CONCESSION_RE.search(text):
        return "hint_request", None
    if has_active_check and _CHECK_OVERRIDE_RE.search(text):
        return "new_topic_query", None
    if _GREETING_RE.fullmatch(text):
        return "social_ack", None
    if _DOCUMENT_QUIZ_RE.search(text):
        return "generate_quiz", None
    if _QUIZ_RE.search(text):
        count_match = re.search(r"\b([1-3])[-\s]*(?:question|questions|q)\b", text, re.I)
        if not count_match:
            count_match = re.search(r"\b(one|two|three)\s+questions?\b", text, re.I)
        count = None
        if count_match:
            value = count_match.group(1).lower()
            count = int(value) if value.isdigit() else {"one": 1, "two": 2, "three": 3}[value]
        return "quiz_request", count
    if _UNDERSTOOD_RE.search(text):
        return "understood_confirmation", None
    if has_turn_context and _ELABORATION_FOLLOWUP_RE.search(text):
        return "hint_request", None
    if has_turn_context and re.search(
        r"\b(?:the|that|this|above|previous)\s+(?:concept|explanation|idea|topic|part)\b",
        text,
        re.IGNORECASE,
    ):
        return "hint_request", None
    if _CONFUSION_RE.search(text):
        return "clarification_request", None
    if has_active_check and _CHECK_HINT_RE.search(text):
        return "hint_request", None
    if _CLARIFICATION_RE.search(text):
        topic = latest_room_topic(recent_room_messages)
        target_terms = {
            token for token in re.findall(r"[a-z0-9]+", _CLARIFICATION_FILLER_RE.sub(" ", text).lower())
            if len(token) > 2 and token not in _TOPIC_STOP_WORDS
        }
        context_terms = {
            token for token in re.findall(r"[a-z0-9]+", (topic or "").lower())
            if len(token) > 2 and token not in _TOPIC_STOP_WORDS
        }
        if topic and target_terms and not target_terms.intersection(context_terms):
            return "new_topic_query", None
        return "clarification_request", None
    if _SOCIAL_ACK_RE.fullmatch(text):
        return "social_ack", None
    if _EMOJI_ACK_RE.fullmatch(text):
        return "social_ack", None
    if has_active_check and not _QUESTION_RE.search(text):
        return "check_answer", None
    return "new_topic_query", None


def latest_substantive_explanation(
    recent_room_messages: list[dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Find the latest assistant explanation usable for a conversational follow-up."""
    messages = list(recent_room_messages or [])
    if any(item.get("createdAt", item.get("created_at")) is not None for item in messages):
        def timestamp(item: dict[str, Any]) -> float:
            value = item.get("createdAt", item.get("created_at"))
            try:
                if hasattr(value, "timestamp"):
                    return float(value.timestamp())
                if isinstance(value, (int, float)):
                    return float(value)
                return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
            except (TypeError, ValueError, OSError):
                return 0.0

        messages.sort(key=timestamp, reverse=True)
    for item in messages:
        if str(item.get("role", "")).upper() != "ASSISTANT":
            continue
        content = item.get("content")
        if not isinstance(content, str) or len(re.findall(r"\w+", content)) < 5:
            continue
        kind = str(item.get("messageType", item.get("message_type", "CHAT"))).upper()
        if kind not in {"SUPPLEMENTARY_EXPLANATION", "RAG", "CHAT", "EXPLANATION"}:
            continue
        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        stage = str(metadata.get("stage", "")).lower()
        source_status = str(metadata.get("sourceStatus", metadata.get("source_status", ""))).lower()
        normalized = content.lstrip().casefold()
        if stage in {"quiz_review", "review"} or source_status in {"out_of_context", "ooc", "unconfirmed"}:
            continue
        if kind in {"QUIZ_REVIEW", "QUIZ"} or normalized.startswith((
            "quiz review", "quiz_review", "that topic appears unrelated to the uploaded pdfs",
            "out of context for this course room",
        )):
            continue
        if normalized.startswith("what part would you like me to explain?"):
            continue
        return item
    return None


async def classify_message_intent_hybrid(
    message: str,
    *,
    has_active_check: bool = False,
    recent_room_messages: list[dict[str, Any]] | None = None,
    active_check_question: str | None = None,
    last_assistant_type: str | None = None,
    domain_label: str = "uploaded course PDFs in this room",
    conversation_context: dict[str, Any] | None = None,
    route_metadata: dict[str, Any] | None = None,
) -> tuple[Intent, int | None]:
    """Use the bounded JSON classifier first; use deterministic intent rules only as fallback.

    State transitions remain in the pending-check router. The fallback is used only
    when the LLM classifier is disabled, cooling down, or unavailable.
    """
    from app.intent_classifier import classify_intent

    result = await classify_intent(
        user_message=message,
        has_active_check=has_active_check,
        active_check_question=active_check_question,
        conversation_context=conversation_context,
    )
    if result is None:
        from app.intent_classifier import classifier_status

        fallback = classify_message_intent(
            message,
            has_active_check=has_active_check,
            recent_room_messages=recent_room_messages,
        )
        status = classifier_status()
        if route_metadata is not None and fallback[0] == "generate_quiz":
            route_metadata.update({"quiz_scope": "document", "doc_id": None})

        logger.info(
            "intent_route classifier=fallback reason=%s cooldown_active=%s has_active_check=%s "
            "active_check_question=%r last_assistant_type=%r target_scope=prior_turn fallback_intent=%s",
            status["reason"], status["cooldown_active"],
            has_active_check, active_check_question,
            last_assistant_type, fallback[0],
        )
        return fallback
    logger.info(
        "intent_route classifier=llm intent=%s confidence=%.3f needs_clarification=%s "
        "target_scope=%s has_active_check=%s active_check_question=%r last_assistant_type=%r",
        result.intent.value, result.confidence, result.needs_clarification,
        result.target_scope.value, has_active_check,
        active_check_question, last_assistant_type,
    )
    if result.intent.value == "reveal_answer":
        if has_active_check and _REVEAL_ANSWER_RE.search(message):
            mapped = "reveal_answer"
        elif has_active_check:
            # A model cannot turn an ambiguous response into a reveal request.
            mapped = classify_message_intent(
                message,
                has_active_check=True,
                recent_room_messages=recent_room_messages,
            )[0]
        else:
            recent_turns = (conversation_context or {}).get("recent_turns", [])
            has_explanation = any(
                isinstance(turn, dict)
                and turn.get("type") in {"rag_answer", "supplementary_context", "hint"}
                and isinstance(turn.get("content"), str)
                and turn["content"].strip()
                for turn in recent_turns
            )
            stripped = _REVEAL_ANSWER_RE.sub(" ", message)
            substantive_terms = [
                token for token in re.findall(r"[a-z0-9]+", stripped.casefold())
                if len(token) > 2 and token not in _TOPIC_STOP_WORDS
            ]
            mapped = "new_topic_query" if substantive_terms else "clarification_request"
            if not substantive_terms and not has_explanation:
                mapped = "clarification_request"
    else:
        mapped = {
            "greeting": "social_ack",
            "acknowledged_understood": "understood_confirmation",
            "check_answer": "check_answer",
            "check_concession": "hint_request",
            "generate_quiz": "generate_quiz",
            "quiz_request": "quiz_request",
            "request_extra_detail": "hint_request" if has_active_check else "clarification_request",
            "override_check": "new_topic_query",
            "new_query": "new_topic_query",
            "out_of_context": "new_topic_query",
        }[result.intent.value]
    if result.intent.value in {"generate_quiz", "quiz_request"} and route_metadata is not None:
        route_metadata.update({
            "quiz_scope": (result.scope.value if result.scope else "document" if result.intent.value == "generate_quiz" else "topic"),
            "doc_id": result.doc_id,
        })
    if has_active_check and _REVEAL_ANSWER_RE.search(message):
        # Explicit owner give-up/answer requests are a post-classifier policy guard.
        mapped = "reveal_answer"
    elif has_active_check and _CHECK_CONCESSION_RE.search(message):
        mapped = "hint_request"
    elif _DOCUMENT_QUIZ_RE.search(message) and not (has_active_check and mapped == "check_answer"):
        # Keep explicit corpus-quiz requests out of the single-query relevance
        # gate, even if the classifier labels them as a new query. Owner check
        # answers/concessions above retain precedence and their state invariants.
        mapped = "generate_quiz"
        if route_metadata is not None:
            route_metadata.update({"quiz_scope": "document", "doc_id": result.doc_id})
    if route_metadata is not None:
        route_metadata.update({
            "classifier_intent": result.intent.value,
            "confidence": result.confidence,
            "needs_clarification": result.needs_clarification,
            "target_scope": result.target_scope.value,
            "search_topic": result.search_topic,
        })
        if mapped == "reveal_answer":
            route_metadata["policy_override"] = "explicit_owner_reveal"
    if result.needs_clarification and mapped not in {"reveal_answer", "generate_quiz", "quiz_request"}:
        return "clarification_request", None
    return mapped, None


def latest_room_topic(messages: list[dict[str, Any]] | None) -> str | None:
    """Return the latest learner topic suitable for resolving a short follow-up."""
    def timestamp(item: dict[str, Any]) -> float:
        value = item.get("createdAt", item.get("created_at"))
        try:
            if hasattr(value, "timestamp"):
                return float(value.timestamp())
            if isinstance(value, (int, float)):
                return float(value)
            return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
        except (TypeError, ValueError, OSError):
            return 0.0

    for item in sorted(messages or [], key=timestamp, reverse=True):
        role = str(item.get("role", "")).upper()
        kind = str(item.get("messageType", item.get("message_type", "CHAT"))).upper()
        content = item.get("content")
        if role == "USER" and kind in {"RAG", "PROMPT", "CHAT"} and isinstance(content, str):
            value = content.strip()
            if value and not _SOCIAL_ACK_RE.fullmatch(value):
                return value[:1000]
    return None
