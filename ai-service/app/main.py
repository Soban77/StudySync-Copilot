import json
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import (
    QWEN_API_KEY,
    QWEN_BASE_URL,
    QWEN_EXPLAINER_MODEL,
    QWEN_RECAP_SUMMARY_MAX_TOKENS,
    stage_max_tokens,
    validate_configuration,
)
from app.memory import evict_room, refresh_recorded_turn
from app.llm_usage import invoke_llm, usage_scope
from app.rag import CHROMA_DIRECTORY, delete_document, delete_room, document_index_status, ingest, stream_answer
from app.schemas import (
    AskRequest,
    ClearMemoryRequest,
    DeleteDocumentRequest,
    DeleteRoomRequest,
    EvaluateCrossQuestionRequest,
    GenerateQuizRequest,
    IngestResponse,
    RecordTurnRequest,
    RecapSummaryRequest,
)
from app.security import require_service_key

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("study-copilot-ai")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.debug("Starting %s", _app.title)
    validate_configuration()
    CHROMA_DIRECTORY.mkdir(parents=True, exist_ok=True)
    from app.qwen_explainer import initialize_pending_check_store

    await initialize_pending_check_store()
    yield


app = FastAPI(title="Study Copilot AI Service", version="1.0.0", lifespan=lifespan)


@app.get("/pending-checks/{room_id}/{participant_id}", dependencies=[Depends(require_service_key)])
async def get_participant_pending_check(room_id: str, participant_id: str):
    from app.qwen_explainer import read_active_pending_check_summary

    try:
        check = await asyncio.to_thread(
            read_active_pending_check_summary,
            room_id,
            participant_id,
        )
    except Exception as error:
        logger.exception("Pending-check read failed")
        raise HTTPException(status_code=503, detail="Pending checks are unavailable") from error
    return {"checks": [check] if check else []}


@app.post("/recap/summarize", dependencies=[Depends(require_service_key)])
async def summarize_recap(request: RecapSummaryRequest):
    from langchain_groq import ChatGroq

    context = {
        "topics_covered": request.topics_covered,
        "sources": request.sources,
        "suggested_next": request.suggested_next,
        "room_notes": request.room_notes,
    }
    prompt = (
        "Write a concise catch-up for a learner returning to a shared course room. "
        "Use only the supplied context. In 3-5 short sentences, summarize covered ideas, "
        "cite source filenames/pages where useful, and end with the suggested next step. "
        "Do not invent facts or sources.\n"
        f"Context: {json.dumps(context, ensure_ascii=False, separators=(',', ':'))}"
    )
    try:
        model = ChatGroq(
            model=QWEN_EXPLAINER_MODEL,
            groq_api_key=QWEN_API_KEY,
            base_url=QWEN_BASE_URL,
            temperature=0.1,
            max_tokens=stage_max_tokens("answer", int(QWEN_RECAP_SUMMARY_MAX_TOKENS)),
            timeout=12,
        )
        with usage_scope(request.room_id or "recap", request.participant_id, request.turn_id):
            response = await asyncio.wait_for(invoke_llm(model, prompt, stage="answer"), timeout=12)
        summary = str(getattr(response, "content", "")).strip()
        if not summary:
            raise RuntimeError("The summarizer returned an empty response")
        return {"summary": summary}
    except asyncio.TimeoutError as error:
        raise HTTPException(status_code=504, detail="Recap summarization timed out") from error
    except Exception as error:
        if getattr(error, "status_code", None) == 429 or error.__class__.__name__ == "RateLimitError":
            raise HTTPException(status_code=429, detail="Recap summarization is rate limited") from error
        logger.exception("Recap summarization failed")
        raise HTTPException(status_code=503, detail="Recap summarization is unavailable") from error


@app.exception_handler(Exception)
async def unhandled_exception(_request, error: Exception):
    logger.exception(
        "Unhandled AI service error (path=%s)",
        _request.url.path,
        exc_info=error,
    )
    return JSONResponse(status_code=500, content={"detail": "Internal AI service error"})


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_service_key)])
async def ingest_document(
    room_id: str = Form(min_length=1, max_length=128),
    document_id: str = Form(min_length=1, max_length=128),
    allow_duplicate: bool = Form(default=False),
    file: UploadFile = File(...),
):
    result = await ingest(room_id, document_id, file, allow_duplicate=allow_duplicate)
    return IngestResponse(document_id=document_id, filename=result[0], chunks=result[1], **result[2])


@app.post("/delete-document", dependencies=[Depends(require_service_key)])
async def delete_document_vectors(request: DeleteDocumentRequest):
    delete_document(request.room_id, request.document_id)
    return {"status": "deleted"}


@app.get("/document-status", dependencies=[Depends(require_service_key)])
async def get_document_status(
    room_id: str = Query(min_length=1, max_length=128),
    document_id: str = Query(min_length=1, max_length=128),
):
    return await asyncio.to_thread(document_index_status, room_id, document_id)


@app.post("/delete-room", dependencies=[Depends(require_service_key)])
async def delete_room_vectors(request: DeleteRoomRequest):
    delete_room(request.room_id)
    return {"status": "deleted"}


@app.post("/clear-memory", dependencies=[Depends(require_service_key)])
async def clear_room_memory(request: ClearMemoryRequest):
    evict_room(request.room_id)
    return {"status": "cleared"}


@app.post("/record-turn", dependencies=[Depends(require_service_key)])
async def record_conversation_turn(request: RecordTurnRequest):
    await refresh_recorded_turn(
        request.room_id,
        request.user,
        request.assistant,
        request.participant_id,
        request.question_turn_id,
    )
    return {"status": "recorded"}


@app.post("/ask", dependencies=[Depends(require_service_key)])
async def ask(request: AskRequest):
    async def events() -> AsyncIterator[str]:
        try:
            with usage_scope(request.room_id, request.participant_id, request.question_turn_id):
                async for event in stream_answer(
                    request.room_id,
                    request.question,
                    participant_id=request.participant_id,
                    force_explain=request.force_explain,
                    question_turn_id=request.question_turn_id,
                    recent_room_messages=request.recent_room_messages,
                ):
                    event.setdefault("question_turn_id", request.question_turn_id)
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except HTTPException as error:
            yield f"data: {json.dumps({'type': 'error', 'text': error.detail})}\n\n"
        except Exception:
            logger.exception("Answer generation failed")
            yield f"data: {json.dumps({'type': 'error', 'text': 'Answer generation failed'})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/evaluate-cross-question", dependencies=[Depends(require_service_key)])
async def evaluate_cross_question(request: EvaluateCrossQuestionRequest):
    from app.qwen_explainer import handle_pending_cross_question_message

    with usage_scope(request.room_id, request.participant_id, request.turn_id):
        result = await handle_pending_cross_question_message(
            request.room_id,
            request.participant_id,
            request.reply,
            request.recent_room_messages,
        )
    action = result["action"]
    should_offer_quiz = (
        (action in {"answer", "understood_confirmation"} and result.get("loop_closed") is True)
        or action == "quiz_request"
    )
    if should_offer_quiz:
        from app.quiz_generator import (
            QuizContext,
            QuizGenerationRateLimitError,
            generate_quiz,
            quiz_payload,
        )

        quiz_context = result.pop("quiz_context", {})
        explanation = str(quiz_context.get("beyond_pdf_explanation", ""))
        cross_question = str(quiz_context.get("cross_question", ""))
        try:
            with usage_scope(request.room_id, request.participant_id, request.turn_id):
                quiz = await generate_quiz(QuizContext(
                    mode="followup",
                    difficulty="followup",
                    requested_question_count=(
                        int(result.get("quiz_question_count", 3))
                        if action == "quiz_request"
                        else 3
                    ),
                    passages=[
                        f"Beyond-the-PDF explanation: {explanation}",
                        f"Understanding check: {cross_question}",
                        f"Evaluation feedback: {result.get('understanding_feedback', '')}",
                    ],
                    followup=cross_question,
                    learner_answer=request.reply,
                    evaluation=str(result.get("understanding_feedback") or ""),
                ))
            result["quiz_offer"] = quiz_payload(quiz)
        except QuizGenerationRateLimitError as error:
            logger.warning(
                "Follow-up quiz generation rate limited (room_id=%s participant_id=%s)",
                request.room_id,
                request.participant_id,
            )
            result["quiz_offer_error"] = str(error)
        except Exception:
            logger.exception(
                "Could not generate follow-up quiz (room_id=%s participant_id=%s)",
                request.room_id,
                request.participant_id,
            )
            result["quiz_offer_error"] = (
                "Your answer was evaluated, but the quick quiz could not be prepared."
            )
    return {
        **result,
        "evaluated": action == "answer",
        "resolved": action in {"understood_confirmation", "reveal_answer"},
        "handled": action not in {"none", "superseded"},
    }


@app.post("/quiz/generate", dependencies=[Depends(require_service_key)])
async def generate_document_quiz(request: GenerateQuizRequest):
    from app.quiz_generator import (
        QuizContext,
        QuizGenerationRateLimitError,
        QuizQuestionCountError,
        generate_quiz,
        quiz_payload,
    )
    from app.rag import quiz_document_passages

    passages = await asyncio.to_thread(
        quiz_document_passages,
        request.room_id,
        request.document_id,
    )
    if not passages:
        raise HTTPException(status_code=404, detail="No indexed passages found for this document")
    try:
        with usage_scope(request.room_id, request.participant_id, request.turn_id):
            quiz = await generate_quiz(QuizContext(
                mode="general",
                difficulty=request.difficulty,  # validated by the request schema
                passages=passages,
            ))
    except QuizGenerationRateLimitError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    except QuizQuestionCountError as error:
        raise HTTPException(
            status_code=502,
            detail=f"Quiz generation could only complete {error.received_count} of 10 questions. Please retry.",
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="Quiz generation failed because the model returned an invalid response. Please try again.",
        ) from error
    return quiz_payload(quiz)
