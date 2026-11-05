from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=4000)


class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int


class DeleteDocumentRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)
    document_id: str = Field(min_length=1, max_length=128)


class DeleteRoomRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=128)
