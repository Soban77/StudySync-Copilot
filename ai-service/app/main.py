import json
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import validate_configuration
from app.memory import evict_room, refresh_recorded_turn
from app.rag import CHROMA_DIRECTORY, delete_document, delete_room, ingest, stream_answer
from app.schemas import (
    AskRequest,
    ClearMemoryRequest,
    DeleteDocumentRequest,
    DeleteRoomRequest,
    EvaluateCrossQuestionRequest,
    GenerateQuizRequest,
    IngestResponse,
    RecordTurnRequest,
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
    file: UploadFile = File(...),
):
    filename, chunks = await ingest(room_id, document_id, file)
    return IngestResponse(document_id=document_id, filename=filename, chunks=chunks)


@app.post("/delete-document", dependencies=[Depends(require_service_key)])
async def delete_document_vectors(request: DeleteDocumentRequest):
    delete_document(request.room_id, request.document_id)
    return {"status": "deleted"}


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
        "resolved": action == "understood_confirmation",
        "handled": action not in {"none", "superseded"},
    }


@app.post("/quiz/generate", dependencies=[Depends(require_service_key)])
async def generate_document_quiz(request: GenerateQuizRequest):
    from app.quiz_generator import (
        QuizContext,
        QuizGenerationRateLimitError,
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
        quiz = await generate_quiz(QuizContext(
            mode="general",
            difficulty=request.difficulty,  # validated by the request schema
            passages=passages,
        ))
    except QuizGenerationRateLimitError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    return quiz_payload(quiz)
