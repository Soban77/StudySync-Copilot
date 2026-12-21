import asyncio
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, patch

from app import rag
from app.quiz_generator import QuizGeneration, QuizQuestion


def sample_quiz() -> QuizGeneration:
    return QuizGeneration(
        mode="general",
        difficulty="medium",
        questions=[QuizQuestion(
            question=f"What does OpenMP reduction combine in case {index}?",
            options=["partial sums", "thread IDs", "source files", "loop labels"],
            correct_option="A",
            explanation="It combines each thread's partial sum after the loop.",
        ) for index in range(10)],
    )


def run_stream(room_id: str, question: str, **kwargs):
    async def collect():
        return [event async for event in rag.stream_answer(room_id, question, **kwargs)]

    return asyncio.run(collect())


class RoomQuizRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pending_route = patch(
            "app.qwen_explainer.handle_pending_cross_question_message",
            new=AsyncMock(return_value={
                "action": "none", "intent": "generate_quiz",
                "quiz_scope": "document", "doc_id": None,
            }),
        )
        self.pending_route.start()
        self.addCleanup(self.pending_route.stop)

    def test_document_quiz_samples_room_corpus_before_relevance_gate_and_cites_real_sources(self) -> None:
        documents = [
            {"document_id": "doc-openmp", "filename": "OpenMP.pdf", "page_count": 14, "chunk_count": 4},
        ]
        passages = [json.dumps({
            "document_id": "doc-openmp", "filename": "OpenMP.pdf", "page": 14,
            "section": "Reduction", "text": "OpenMP reduction combines each thread's partial sum after the loop.",
        })]
        with patch("app.rag.room_quiz_passages", return_value=(documents, passages)) as corpus, \
             patch("app.quiz_generator.generate_quiz", new=AsyncMock(return_value=sample_quiz())), \
             patch("app.rag._hybrid_retrieve") as retrieve:
            events = run_stream("room-a", "generate a quiz for the whole PDF", participant_id="student-a")

        corpus.assert_called_once_with("room-a", None)
        retrieve.assert_not_called()
        offer = next(event["quiz_offer"] for event in events if event["type"] == "quiz-offer")
        self.assertEqual(offer["mode"], "general")
        self.assertEqual(len(offer["questions"]), 10)
        for question in offer["questions"]:
            self.assertEqual(question["source_doc_id"], "doc-openmp")
            self.assertEqual(question["page_anchor"], {
                "document_id": "doc-openmp", "filename": "OpenMP.pdf", "page": 14,
            })
        sources = next(event["sources"] for event in events if event["type"] == "sources")
        self.assertEqual(sources[0]["document_id"], "doc-openmp")
        self.assertEqual(sources[0]["page"], 14)

    def test_empty_room_returns_upload_message_without_ooc_or_quiz_call(self) -> None:
        with patch("app.rag.room_quiz_passages", return_value=([], [])), \
             patch("app.quiz_generator.generate_quiz", new=AsyncMock()) as generate, \
             patch("app.rag._hybrid_retrieve") as retrieve:
            events = run_stream("empty-room", "generate a quiz for the whole PDF", participant_id="student-a")

        answer = " ".join(str(event.get("text", "")) for event in events)
        self.assertIn("There are no PDFs attached", answer)
        self.assertNotIn("unrelated to the uploaded PDFs", answer)
        self.assertEqual(next(event for event in events if event["type"] == "sources")["sources"], [])
        generate.assert_not_awaited()
        retrieve.assert_not_called()

    def test_stream_answer_coerces_model_string_page_anchors(self) -> None:
        payload = {
            "mode": "general",
            "difficulty": "medium",
            "questions": [{
                "question": f"What does OpenMP reduction combine in case {index}?",
                "options": ["partial sums", "thread IDs", "source files", "loop labels"],
                "correct_option": "A",
                "explanation": "It combines each thread's partial sum after the loop.",
                "source_doc_id": "doc-openmp",
                "page_anchor": r"OpenMP_chapter_5_(a).pdf:14",
            } for index in range(10)],
        }
        model = SimpleNamespace(ainvoke=AsyncMock(return_value=SimpleNamespace(content=json.dumps(payload))))
        fake_module = ModuleType("langchain_groq")
        fake_module.ChatGroq = lambda **_kwargs: model
        passages = [json.dumps({
            "document_id": "doc-openmp", "filename": "OpenMP_chapter_5_(a).pdf",
            "page": 14, "section": "Reduction", "text": "OpenMP reduction combines partial sums.",
        })]
        with patch("app.rag.room_quiz_passages", return_value=([
            {"document_id": "doc-openmp", "filename": "OpenMP_chapter_5_(a).pdf", "page_count": 14, "chunk_count": 1},
        ], passages)), \
             patch.dict(sys.modules, {"langchain_groq": fake_module}), \
             patch("app.quiz_generator.QWEN_API_KEY", "test-key"):
            events = run_stream("room-a", "generate a quiz for the whole PDF", participant_id="student-a")

        offer = next(event["quiz_offer"] for event in events if event["type"] == "quiz-offer")
        self.assertEqual(offer["questions"][0]["source_doc_id"], "doc-openmp")
        self.assertEqual(offer["questions"][0]["page_anchor"], {
            "document_id": "doc-openmp", "filename": "OpenMP_chapter_5_(a).pdf", "page": 14,
        })

    def test_stream_answer_returns_clear_fallback_if_count_completion_remains_short(self) -> None:
        def question(index: int) -> dict[str, object]:
            return {
                "question": f"OpenMP question {index}?",
                "options": [f"Option {index}-{letter}" for letter in "ABCD"],
                "correct_option": "A",
                "explanation": "A concise course-grounded explanation.",
            }

        initial = json.dumps({
            "mode": "general", "difficulty": "medium",
            "questions": [question(index) for index in range(8)],
        })
        completion = json.dumps({"questions": [question(8)]})
        responses = [initial, completion]
        fake_module = ModuleType("langchain_groq")
        fake_module.ChatGroq = lambda **_kwargs: SimpleNamespace(
            ainvoke=AsyncMock(side_effect=lambda _prompt: SimpleNamespace(
                content=responses.pop(0), response_metadata={"finish_reason": "stop"},
            ))
        )
        passages = [json.dumps({
            "document_id": "doc-openmp", "filename": "OpenMP.pdf", "page": 2,
            "text": "OpenMP passage about parallel regions.",
        })]
        with patch("app.rag.room_quiz_passages", return_value=([{
            "document_id": "doc-openmp", "filename": "OpenMP.pdf", "page_count": 2, "chunk_count": 1,
        }], passages)), \
             patch.dict(sys.modules, {"langchain_groq": fake_module}), \
             patch("app.quiz_generator.QWEN_API_KEY", "test-key"):
            events = run_stream("room-a", "generate a quiz for the whole PDF", participant_id="student-a")

        answer = " ".join(str(event.get("text", "")) for event in events)
        self.assertIn("could only complete 9 of 10", answer)
        self.assertFalse(any(event["type"] == "quiz-offer" for event in events))
        self.assertEqual(next(event["sources"] for event in events if event["type"] == "sources"), [])


if __name__ == "__main__":
    unittest.main()
