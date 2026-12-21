from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=4000)
    participant_id: str | None = Field(default=None, max_length=128)
    question_turn_id: str | None = Field(default=None, max_length=128)
    recent_room_messages: list[dict] = Field(default_factory=list, max_length=50)
    force_explain: bool = False


class EvaluateCrossQuestionRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)
    participant_id: str = Field(min_length=1, max_length=128)
    reply: str = Field(min_length=1, max_length=4000)
    turn_id: str | None = Field(default=None, max_length=128)
    recent_room_messages: list[dict] = Field(default_factory=list, max_length=50)


class GenerateQuizRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=128)
    difficulty: str = Field(pattern=r"^(easy|medium|hard)$")
    participant_id: str | None = Field(default=None, max_length=128)
    turn_id: str | None = Field(default=None, max_length=128)


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int
    similar_document_id: str | None = None
    similar_filename: str | None = None
    overlap_ratio: float = 0.0
    duplicate_status: str = "none"


class DeleteDocumentRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=128)


class DeleteRoomRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)


class ClearMemoryRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)


class RecordTurnRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)
    user: str = Field(min_length=1, max_length=4000)
    assistant: str = Field(min_length=1, max_length=20_000)
    participant_id: str | None = Field(default=None, max_length=128)
    question_turn_id: str | None = Field(default=None, max_length=128)


class RecapSummaryRequest(BaseModel):
    room_id: str | None = Field(default=None, max_length=128)
    participant_id: str | None = Field(default=None, max_length=128)
    turn_id: str | None = Field(default=None, max_length=128)
    topics_covered: list[str] = Field(default_factory=list, max_length=15)
    sources: list[dict] = Field(default_factory=list, max_length=40)
    suggested_next: list[str] = Field(default_factory=list, max_length=2)
    room_notes: str | None = Field(default=None, max_length=1200)
