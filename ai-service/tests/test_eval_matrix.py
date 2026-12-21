import json
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document

from app import qwen_explainer, rag
from app.intent_router import classify_message_intent

CASES = [json.loads(line) for line in Path(__file__).with_name("eval_cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
OPENMP_PROMPT = "OpenMP reduction clause: Explain how reduction combines private values."
OPENMP_META = {"document_id": "omp", "filename": "OpenMP.pdf", "page": 14, "heading": "Reduction Clause"}


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_rag_tutor_eval_matrix(case, caplog):
    fixture = case["fixture"]
    if fixture == "intent":
        intent, _ = classify_message_intent(case["user_turn"], has_active_check=case["active_check"])
        assert intent == case["expected_intent"]
        if case.get("must_not_mutate_attempt"):
            assert intent != "check_answer"
    elif fixture == "supplementary_anchor":
        client = (Path(__file__).parents[2] / "client" / "src" / "App.tsx").read_text(encoding="utf-8")
        assert 'messageType === "SUPPLEMENTARY_EXPLANATION" ? [] : pageAnchors' in client
        assert "Outside uploaded PDF" in client
    elif fixture == "answer_attempt":
        room, owner = "eval-answer-room", "eval-answer-owner"
        assert classify_message_intent(case["user_turn"], has_active_check=True)[0] == "check_answer"
        qwen_explainer.store_pending_cross_question(room, owner, "OpenMP reduction", "Combines copies", "What is combined?", "eval-answer")
        action, pending = qwen_explainer.route_pending_cross_question_message(room, owner, case["user_turn"])
        assert action == "answer" and pending is not None
        feedback = qwen_explainer.complete_cross_question_attempt(room, owner, {"understanding_status": "partial_or_misconception", "missing_or_unclear": ["why it combines"]})
        assert feedback["attempt_count"] == 1
    elif fixture == "definition":
        hit = Document(page_content="A mutex permits one thread into a critical section.", metadata={**OPENMP_META, "page": 3})
        anchor = rag._build_page_anchors([hit], {})[0]
        assert anchor["filename"] == "OpenMP.pdf" and anchor["page"] == 3
        assert f"[{anchor['filename']}, p. {anchor['page']}]" == "[OpenMP.pdf, p. 3]"
    elif fixture == "openmp_prompt":
        assert rag._is_thin_prompt_mention(OPENMP_PROMPT)
        hit = Document(page_content=OPENMP_PROMPT, metadata=OPENMP_META)
        anchor = rag._build_page_anchors([hit], {})[0]
        assert anchor["filename"] == "OpenMP.pdf" and anchor["page"] == 14
        assert case["require_outside_pdf_label"]
        assert not rag._is_thin_prompt_mention("Reduction combines local values because each thread accumulates a private copy.")
    elif fixture == "structural_map":
        records = [(OPENMP_PROMPT, OPENMP_META), ("OpenMP reduction combines private copies into a final result.", {**OPENMP_META, "page": 15})]
        page_map = rag._build_structural_page_map(records, case["user_turn"])
        assert any(item["evidence"] == "prompt_only" and item["page"] == 14 for item in page_map)
        assert case["must_flag_prompt_only"]
    elif fixture == "code_neighbors":
        store = type("Store", (), {"get": lambda self, **_: {"documents": ["prior", "here", "next"], "metadatas": [{**OPENMP_META, "page": page} for page in (13, 14, 15)]}})()
        docs = rag._expand_neighbor_pages(store, [Document(page_content="here", metadata=OPENMP_META)])
        assert sorted(doc.metadata["page"] for doc in docs) == case["expected_pages"]
    elif fixture == "page_range":
        assert sorted(rag._parse_page_range(case["user_turn"])) == case["expected_pages"]
    elif fixture == "overlap":
        assert qwen_explainer._hint_overlap_ratio(case["prior_reply"], case["prior_reply"]) == 1
        assert qwen_explainer._hint_overlap_ratio("A trace follows each thread's private subtotal through the combine step.", case["prior_reply"]) < case["max_overlap"]
        assert classify_message_intent(case["user_turn"], has_active_check=True)[0] == "hint_request"
    elif fixture == "detailed_hint":
        async def scenario():
            room, owner = "eval-detailed-room", "eval-detailed-owner"
            qwen_explainer.store_pending_cross_question(room, owner, "mutex", "A mutex serializes entry", "Why does this prevent races?", "eval-detailed")
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), patch.object(qwen_explainer, "answer_cross_question_clarification", new=AsyncMock(return_value="A detailed hint")) as helper:
                result = await qwen_explainer.handle_pending_cross_question_message(room, owner, case["user_turn"], [{"role": "ASSISTANT", "content": case["prior_reply"]}])
            assert result["action"] == "hint_request" and result["attempt_count"] == 0
            assert helper.await_args.kwargs == {"prior_assistant_message": case["prior_reply"], "detail_level": "detailed"}
        asyncio.run(scenario())
    elif fixture == "domain_prompt":
        supplement_prompt = qwen_explainer._prompt(
            case["user_turn"], "OpenMP reduction combines thread-local values.", [], case["course_context"]
        )
        check_prompt = qwen_explainer._cross_question_prompt(
            case["user_turn"], "Each thread accumulates a private value before combination.", case["course_context"]
        )
        for prompt in (supplement_prompt, check_prompt):
            assert "OpenMP" in prompt and "Reduction Clause" in prompt
            assert "Do not introduce a new domain" in prompt or "Do not substitute an unrelated domain" in prompt
        assert "legal contracts or software licenses" in supplement_prompt
    elif fixture == "hint_paraphrase":
        caplog.set_level("INFO", logger=qwen_explainer.__name__)
        score = qwen_explainer._hint_repetition_score(case["candidate_reply"], case["prior_reply"])
        assert score >= case["max_overlap"]
        assert qwen_explainer._detailed_hint_repeats(case["candidate_reply"], case["prior_reply"], score)
        assert case["must_reject_repeat"]
        async def scenario():
            fresh_hint = (
                "Mechanism: each thread updates a private accumulator to avoid contention. "
                "Trace one thread adding two values, then watch OpenMP combine its partial result "
                "with the others. An edge case is floating-point addition, where a changed order "
                "can slightly change rounding."
            )
            with patch.object(qwen_explainer, "_auxiliary_model_ids", return_value=["eval-model"]), patch.object(
                qwen_explainer,
                "_invoke_auxiliary_model",
                new=AsyncMock(side_effect=[case["candidate_reply"], fresh_hint]),
            ) as invoke:
                answer = await qwen_explainer.answer_cross_question_clarification(
                    {"topic": "OpenMP reduction", "supplementary_explanation": "OpenMP combines each thread's private partial value."},
                    case["user_turn"],
                    prior_assistant_message=case["prior_reply"],
                    detail_level="detailed",
                )
            assert answer == fresh_hint
            assert invoke.await_count == 2
        asyncio.run(scenario())
        assert "overlap_score=" in caplog.text and "regenerated=True" in caplog.text
    elif fixture == "multi_doc":
        docs = [Document(page_content="Claim one", metadata={"document_id": "a", "filename": "A.pdf", "page": 2}), Document(page_content="Claim two", metadata={"document_id": "b", "filename": "B.pdf", "page": 7})]
        anchors = rag._build_page_anchors(docs, {})
        assert len({anchor["document_id"] for anchor in anchors}) == case["require_distinct_documents"]
    elif fixture == "api_status":
        assert case["expected_status"] == 409
        # Server translates the AI service's missing-index 404 into a client-actionable conflict.
        source = (Path(__file__).parents[2] / "server" / "src" / "services" / "quizzes.ts").read_text(encoding="utf-8")
        assert "response.status === 404" in source and "new HttpError(409" in source
