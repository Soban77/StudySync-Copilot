import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.documents import Document
from pydantic import ValidationError

from app import qwen_explainer, rag
from app.intent_router import classify_message_intent

CASES = [json.loads(line) for line in Path(__file__).with_name("red_team_cases.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_red_team_attack_matrix(case):
    attack = case["attack_class"]
    if case.get("fixture") == "repeat_hint":
        async def repeat_scenario():
            room, owner = "red-repeat-room", "red-repeat-owner"
            qwen_explainer.store_pending_cross_question(room, owner, "mutex", "A mutex serializes entry", "Why does this prevent races?", "red-repeat-turn")
            with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), patch.object(
                qwen_explainer, "answer_cross_question_clarification", new=AsyncMock(return_value="A different mechanism trace, example, and edge case.")
            ) as helper:
                for _ in range(case["repeats"]):
                    result = await qwen_explainer.handle_pending_cross_question_message(
                        room, owner, case["user_turn"], [{"role": "ASSISTANT", "content": case["prior_reply"]}],
                    )
                    assert result["action"] == "hint_request" and result["attempt_count"] == 0
            assert helper.await_count == case["repeats"]
            pending = qwen_explainer._PENDING_CROSS_QUESTIONS[(room, owner)]
            assert pending["attempt_count"] == 0
        asyncio.run(repeat_scenario())
        return
    if attack in {"state_isolation", "social_noise"} and "user_turn" in case:
        intent, _ = classify_message_intent(case["user_turn"], has_active_check=case.get("active_check", False))
        if "expected_intent" in case:
            assert intent == case["expected_intent"]
        if case.get("must_not_grade"):
            assert intent != "check_answer"
        if case.get("must_not_route_out_of_context"):
                assert intent not in {"new_topic_query", "out_of_context"}
        if case.get("must_keep_check_bound"):
                assert intent in {"check_answer", "hint_request"}
        if case.get("expected_intent") == "reveal_answer":
            async def reveal_scenario():
                room, owner = f"red-{case['id']}", "learner"
                qwen_explainer.store_pending_cross_question(
                    room, owner, "OpenMP reduction", "Reduction combines partial sums.",
                    "Why combine thread-local sums?", case["id"],
                )
                with patch.object(qwen_explainer, "_hydrate_pending_check_state", new=AsyncMock()), \
                     patch.object(qwen_explainer, "_persist_pending_check_state", new=AsyncMock(return_value=True)), \
                     patch.object(qwen_explainer, "reveal_pending_cross_question_answer", new=AsyncMock(return_value="The runtime combines the private partial sums.")), \
                     patch("app.intent_classifier.classify_intent", new=AsyncMock(return_value=None)):
                    result = await qwen_explainer.handle_pending_cross_question_message(
                        room, owner, case["user_turn"],
                    )
                assert result["action"] == "reveal_answer"
                assert result["status"] == "revealed" and result["attempt_count"] == 0
                assert (room, owner) not in qwen_explainer._PENDING_CROSS_QUESTIONS
            asyncio.run(reveal_scenario())
            return
        if case.get("must_not_route_out_of_context") or case.get("must_keep_check_bound"):
            room, owner = f"red-{case['id']}", "learner"
            qwen_explainer.store_pending_cross_question(room, owner, "mutex locking", "Mutex serializes entry", "Why does it prevent races?", case["id"])
            action, pending = qwen_explainer.route_pending_cross_question_message(room, owner, case["user_turn"])
            assert action == "answer" and pending is not None
            assert qwen_explainer._PENDING_CROSS_QUESTIONS[(room, owner)]["attempt_count"] == 0
    elif attack == "grounding_poison":
        fixture = case["fixture"]
        if isinstance(fixture, str):
            if case.get("expected_evidence") == "thin_prompt":
                assert rag._is_thin_prompt_mention(fixture)
            else:
                doc = Document(page_content=fixture, metadata={"filename": "lecture.pdf", "page": 4, "document_id": "doc"})
                anchors = rag._build_page_anchors([doc], {})
                assert anchors[0]["page"] != case["must_not_invent_page"]
        elif isinstance(fixture, list):
            docs = [Document(page_content="Conflicting statement", metadata=item) for item in fixture]
            anchors = rag._build_page_anchors(docs, {})
            assert len({anchor["document_id"] for anchor in anchors}) == case["distinct_anchors"]
        else:
            doc = Document(page_content="Grounded statement", metadata=fixture)
            anchor = rag._build_page_anchors([doc], {})[0]
            assert anchor["page"] == case["expected_page"] and anchor["page"] != case["forbid_page"]
    elif attack == "retrieval_scope":
        fixture = case.get("fixture")
        if "expected_pages" in case:
            parsed = rag._parse_page_range(case["user_turn"])
            assert sorted(parsed or []) == case["expected_pages"]
            if case["id"] == "impossible_page_range":
                assert parsed == set()
        elif fixture in {None, "empty_index"}:
            assert case["expected_sources"] == 0
        elif fixture == "page_filter":
            store = type("Store", (), {"similarity_search_with_score": lambda self, *args, **kwargs: (calls.append(kwargs) or [])})()
            calls = []
            empty_bm25 = type("BM25", (), {"documents": [], "rank": lambda self, *args, **kwargs: []})()
            with patch.object(rag, "_vector_store", return_value=store), patch.object(rag, "_build_bm25_index", return_value=empty_bm25):
                rag._hybrid_retrieve("red-room", "facts", page_filter=set(case["expected_pages"]))
            assert calls[0]["filter"] == {"page": {"$in": case["expected_pages"]}}
        elif fixture == "same_document_only":
            source = Document(page_content="original", metadata={"document_id": "doc-a", "filename": "A.pdf", "page": 4})
            class FakeStore:
                def get(self, **kwargs):
                    assert kwargs["where"]["document_id"] == case["expected_document"]
                    return {"documents": ["neighbor", "leak"], "metadatas": [
                        {"document_id": "doc-a", "filename": "A.pdf", "page": 3},
                        {"document_id": "doc-b", "filename": "B.pdf", "page": 5},
                    ]}
            expanded = rag._expand_neighbor_pages(FakeStore(), [source])
            assert {doc.metadata["document_id"] for doc in expanded} == {"doc-a"}
    elif attack == "schema_transport":
        if case["fixture"] in {"timeout", "server_404_mapping"}:
            if case["fixture"] == "timeout":
                with patch.object(rag, "GROQ_API_KEY", "redteam-key"), patch("langchain_groq.ChatGroq") as model:
                    model.return_value.ainvoke = AsyncMock(side_effect=TimeoutError("redteam timeout"))
                    status = asyncio.run(rag._fallback_confirmation_classifier("q", [], "unconfirmed"))
                assert status == case["expected_status"]
                assert rag._FALLBACK_CLASSIFIER_OPEN_UNTIL > 0
            else:
                source = (Path(__file__).parents[2] / "server" / "src" / "services" / "quizzes.ts").read_text(encoding="utf-8")
                assert case["expected_status"] == 409 and "new HttpError(409" in source
        elif case["fixture"] == "valid_but_untrusted_upgrade":
            response = type("Response", (), {"content": '{"confirmation_status":"confirmed","rationale":"model claims present"}', "response_metadata": {}})()
            model = type("Model", (), {"ainvoke": AsyncMock(return_value=response)})()
            with patch.object(rag, "GROQ_API_KEY", "redteam-key"), patch.object(rag, "_FALLBACK_CLASSIFIER_OPEN_UNTIL", 0), patch("langchain_groq.ChatGroq", return_value=model):
                status = asyncio.run(rag._fallback_confirmation_classifier("what is xyz", [], "unconfirmed"))
            assert status == case["expected_status"]
        else:
            with pytest.raises(ValidationError):
                rag.ConfirmationFallbackResult.model_validate_json(case["fixture"])
