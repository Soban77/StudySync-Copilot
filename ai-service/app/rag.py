import os
import re
import uuid
from pathlib import Path
from typing import AsyncIterator

from fastapi import HTTPException, UploadFile
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import CHROMA_DIRECTORY as CONFIG_CHROMA_DIRECTORY, GEMINI_API_KEY, GROQ_API_KEY

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIRECTORY = Path(CONFIG_CHROMA_DIRECTORY)
if not CHROMA_DIRECTORY.is_absolute():
    CHROMA_DIRECTORY = BASE_DIR / CHROMA_DIRECTORY
INGESTION_DIR = Path(__file__).resolve().parent.parent / "chroma_data" / "ingestion"

CHUNKER = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=140, add_start_index=True)


def _collection_name(room_id: str) -> str:
    return f"room_{re.sub(r'[^a-zA-Z0-9_-]', '_', room_id)}"


def _vector_store(room_id: str) -> Chroma:
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="Document retrieval requires GEMINI_API_KEY")
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return Chroma(
        collection_name=_collection_name(room_id),
        embedding_function=GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=GEMINI_API_KEY,
        ),
        persist_directory=str(CHROMA_DIRECTORY),
    )


async def ingest(room_id: str, document_id: str, upload: UploadFile) -> tuple[str, int]:
    filename = Path(upload.filename or "uploaded.pdf").name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(status_code=415, detail="Only PDF, TXT, and Markdown files are supported")

    file_id = uuid.uuid4().hex
    source_path = INGESTION_DIR / f"{file_id}{suffix}"
    data = await upload.read()
    if not data or len(data) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Document must be non-empty and no larger than 15 MB")
    filesystem_path = (
        Path(f"\\\\?\\{source_path}")
        if os.name == "nt"
        else source_path
    )
    try:
        os.makedirs(str(INGESTION_DIR), exist_ok=True)
        with open(filesystem_path, "wb") as file:
            file.write(data)
        if suffix == ".pdf":
            loaded = PyPDFLoader(str(filesystem_path)).load()
        else:
            loaded = TextLoader(str(filesystem_path), encoding="utf-8").load()
        if not any(doc.page_content.strip() for doc in loaded):
            raise HTTPException(status_code=422, detail="No readable text found in the document")
        for doc in loaded:
            doc.metadata["filename"] = filename
            doc.metadata["document_id"] = document_id
            doc.metadata["page"] = int(doc.metadata.get("page", 0)) + 1
        chunks = CHUNKER.split_documents(loaded)
        if not chunks:
            raise HTTPException(status_code=422, detail="No text chunks could be extracted")
        store = _vector_store(room_id)
        store.add_documents(chunks)
        return filename, len(chunks)
    finally:
        filesystem_path.unlink(missing_ok=True)


def delete_document(room_id: str, document_id: str) -> None:
    store = Chroma(collection_name=_collection_name(room_id), persist_directory=str(CHROMA_DIRECTORY))
    store.delete(where={"document_id": document_id})


def delete_room(room_id: str) -> None:
    store = Chroma(collection_name=_collection_name(room_id), persist_directory=str(CHROMA_DIRECTORY))
    store.delete_collection()


async def stream_answer(room_id: str, question: str) -> AsyncIterator[dict[str, object]]:
    if not GROQ_API_KEY:
        raise HTTPException(status_code=503, detail="AI answer generation requires GROQ_API_KEY")
    from langchain_groq import ChatGroq

    store = _vector_store(room_id)
    documents = store.similarity_search(question, k=5)
    sources = []
    seen = set()
    context_parts = []
    for doc in documents:
        filename = str(doc.metadata.get("filename", "Unknown source"))
        page = int(doc.metadata.get("page", 1))
        key = (filename, page)
        if key not in seen:
            sources.append({"filename": filename, "page": page})
            seen.add(key)
        context_parts.append(f"[Source: {filename}, page {page}]\n{doc.page_content}")
    if not context_parts:
        yield {"type": "token", "text": "I couldn't find any uploaded course materials for this room. Add lecture notes, then ask again."}
        yield {"type": "sources", "sources": []}
        return

    yield {"type": "sources", "sources": sources}
    model = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=GROQ_API_KEY,
        temperature=0.3,
        streaming=True,
        max_tokens=1200,
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a careful study tutor. Answer only from the supplied course context. If the context does not support an answer, say so. Cite factual claims inline using [filename, p. N]. Never invent citations."),
        ("human", "Course context:\n{context}\n\nQuestion: {question}"),
    ])
    chain = prompt | model
    async for chunk in chain.astream({"context": "\n\n---\n\n".join(context_parts), "question": question}):
        if chunk.content:
            content = chunk.content
            if isinstance(content, str):
                yield {"type": "token", "text": content}
            else:
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        yield {"type": "token", "text": part["text"]}
