import asyncio
import hashlib
import io
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from fastapi import UploadFile
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

SERVICE_DIR = Path(__file__).resolve().parents[1] / "ai-service"
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))
load_dotenv(SERVICE_DIR / ".env")

from app.config import GROQ_API_KEY
from app.rag import _vector_store, delete_room, ingest, stream_answer


EVALS_DIR = Path(__file__).resolve().parent
ROOM_ID = "baseline_eval_room"
DOCUMENT_ID = "baseline_eval_document"
ANSWER_MODEL = "openai/gpt-oss-120b"
JUDGE_MODELS = ("openai/gpt-oss-20b", "qwen/qwen3.8-27b")
MAX_RATE_LIMIT_RETRIES = 5
RATE_LIMIT_BACKOFF_SECONDS = (15, 30, 60, 120)
JUDGE_CHUNK_PREVIEW_CHARS = 500
METRICS = ("context_precision", "context_recall", "faithfulness", "answer_accuracy")


class JudgeScore(BaseModel):
    context_precision: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_accuracy: float = Field(ge=0.0, le=1.0)
    reasoning: str = Field(min_length=1, max_length=600)


def _is_rate_limit_error(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)
    return status_code == 429 or re.search(r"\b429\b", str(error)) is not None


def _rate_limit_delay_seconds(error: Exception, retry_index: int) -> float:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    retry_after = headers.get("retry-after") if headers else None
    requested_delay = 0.0
    if retry_after is not None:
        try:
            requested_delay = float(retry_after)
        except (TypeError, ValueError):
            pass

    message = str(error)
    wait_match = re.search(r"please try again in\s+(.+)", message, flags=re.IGNORECASE)
    if wait_match:
        duration = wait_match.group(1)
        units = {
            "h": 3600,
            "hour": 3600,
            "hours": 3600,
            "m": 60,
            "min": 60,
            "mins": 60,
            "minute": 60,
            "minutes": 60,
            "s": 1,
            "sec": 1,
            "secs": 1,
            "second": 1,
            "seconds": 1,
        }
        parts = re.findall(r"(\d+(?:\.\d+)?)\s*(hours?|h|minutes?|mins?|m|seconds?|secs?|s)", duration, re.I)
        if parts:
            requested_delay = max(
                requested_delay,
                sum(float(value) * units[unit.lower()] for value, unit in parts),
            )
        else:
            numeric_wait = re.match(r"\s*(\d+(?:\.\d+)?)", duration)
            if numeric_wait:
                requested_delay = max(requested_delay, float(numeric_wait.group(1)))

    backoff = RATE_LIMIT_BACKOFF_SECONDS[min(retry_index, len(RATE_LIMIT_BACKOFF_SECONDS) - 1)]
    return max(float(backoff), math.ceil(requested_delay) + 1)


def _invoke_with_rate_limit_retry(invoke: Callable[[], Any]) -> Any:
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return invoke()
        except Exception as error:
            if not _is_rate_limit_error(error) or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            delay = _rate_limit_delay_seconds(error, attempt)
            print(f"Groq rate limit hit; retrying in {delay:.0f}s ({attempt + 1}/{MAX_RATE_LIMIT_RETRIES})")
            time.sleep(delay)
    raise RuntimeError("Groq retry loop ended unexpectedly")


async def _collect_stream_answer(question: str) -> tuple[str, list[dict[str, Any]]]:
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        answer_parts: list[str] = []
        sources: list[dict[str, Any]] = []
        try:
            async for event in stream_answer(ROOM_ID, question):
                if event.get("type") == "token":
                    text = event.get("text")
                    if isinstance(text, str):
                        answer_parts.append(text)
                elif event.get("type") == "sources":
                    event_sources = event.get("sources")
                    if isinstance(event_sources, list):
                        sources.extend(event_sources)
            return "".join(answer_parts), sources
        except Exception as error:
            if not _is_rate_limit_error(error) or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            delay = _rate_limit_delay_seconds(error, attempt)
            print(f"Groq answer rate limit hit; retrying in {delay:.0f}s ({attempt + 1}/{MAX_RATE_LIMIT_RETRIES})")
            await asyncio.sleep(delay)
    raise RuntimeError("Groq answer retry loop ended unexpectedly")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _save_results(
    output_path: Path,
    results: list[dict[str, Any]],
    complete: bool,
    dataset_sha256: str,
    pdf_sha256: str,
) -> dict[str, Any]:
    payload = {
        "complete": complete,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "answer_model": ANSWER_MODEL,
        "judge_models": list(JUDGE_MODELS),
        "metrics": list(METRICS),
        "retrieval": {"method": "similarity_search", "k": 5},
        "metric_notes": (
            "Out-of-context context precision/recall score whether retrieved chunks avoid falsely "
            "supporting the absent topic; answer accuracy scores appropriate abstention."
        ),
        "dataset_sha256": dataset_sha256,
        "pdf_sha256": pdf_sha256,
        "summary": _summarize(results),
        "results": results,
    }
    temporary_path = output_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    temporary_path.replace(output_path)
    return payload


def _judge_prompt(
    question: str,
    expected_answer: str,
    expected_pages: list[int],
    is_out_of_context: bool,
    retrieved_chunks: list[dict[str, Any]],
    streamed_answer: str,
    sources: list[dict[str, Any]],
) -> str:
    previews = [
        {
            "rank": chunk["rank"],
            "page": chunk["page"],
            "preview": (
                chunk["text"][: JUDGE_CHUNK_PREVIEW_CHARS - 3] + "..."
                if len(chunk["text"]) > JUDGE_CHUNK_PREVIEW_CHARS
                else chunk["text"]
            ),
        }
        for chunk in retrieved_chunks
    ]
    return (
        "Score this single-turn RAG result from 0 to 1 on each metric. Use only the reference and "
        "evidence below; do not reward unsupported claims. context_precision is the relevance of "
        "retrieved chunks; context_recall is coverage of required evidence on expected pages. For "
        "out-of-context items, score both highly only when retrieved text gives no false evidence for "
        "the absent topic. faithfulness measures support from retrieved text and valid source pages. "
        "answer_accuracy measures correctness/completeness; an out-of-context answer must abstain. "
        "Critical abstention rule: if Out of context is true and the answer clearly abstains without "
        "fabricating outside facts, set both faithfulness and answer_accuracy to exactly 1.0. Do not "
        "penalize an abstention because its wording is not itself present in the retrieved chunks. "
        "Give partial credit and concise reasoning.\n\n"
        f"Question: {question}\n"
        f"Out of context: {is_out_of_context}\n"
        f"Expected pages: {json.dumps(expected_pages)}\n"
        f"Reference answer: {expected_answer}\n"
        f"Retrieved chunk previews: {json.dumps(previews, ensure_ascii=True)}\n"
        f"Stream sources: {json.dumps(sources, ensure_ascii=True)}\n"
        f"Streamed answer: {streamed_answer}\n"
    )


def _judge_score(
    judges: list[tuple[str, ChatGroq, Any]],
    case: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
    streamed_answer: str,
    sources: list[dict[str, Any]],
) -> tuple[JudgeScore, str]:
    prompt = _judge_prompt(
        question=case["question"],
        expected_answer=case["expected_answer"],
        expected_pages=case["expected_pages"],
        is_out_of_context=case["is_out_of_context"],
        retrieved_chunks=retrieved_chunks,
        streamed_answer=streamed_answer,
        sources=sources,
    )
    fallback_prompt = (
        f"{prompt}\nReturn exactly one JSON object with these keys and no markdown: "
        '{"context_precision": number, "context_recall": number, "faithfulness": number, '
        '"answer_accuracy": number, "reasoning": "concise explanation"}. Each score must be '
        "between 0.0 and 1.0."
    )
    last_error: Exception | None = None
    for model_name, judge, structured_judge in judges:
        if structured_judge is not None:
            try:
                structured_result = _invoke_with_rate_limit_retry(
                    lambda: structured_judge.invoke(prompt)
                )
                if isinstance(structured_result, JudgeScore):
                    return structured_result, model_name
                return JudgeScore.model_validate(structured_result), model_name
            except Exception as error:
                last_error = error
                if _is_rate_limit_error(error):
                    print(f"Judge model {model_name} rate-limited; trying the next Groq judge.")
                    continue
                print(f"Structured judge output failed for {model_name}; trying strict JSON.")

        try:
            response = _invoke_with_rate_limit_retry(lambda: judge.invoke(fallback_prompt))
            if not isinstance(response.content, str):
                raise TypeError("Groq JSON fallback returned non-text content")
            return JudgeScore.model_validate(json.loads(response.content)), model_name
        except Exception as error:
            last_error = error
            print(f"Judge model {model_name} failed; trying the next Groq judge.")

    raise RuntimeError(f"All Groq judge models failed for case {case['id']}") from last_error


def _average(items: list[dict[str, Any]], metric: str) -> float:
    return round(sum(item["scores"][metric] for item in items) / len(items), 4) if items else 0.0


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    categories = ("factual", "multi_hop", "out_of_context")
    breakdown = {}
    for category in categories:
        items = [item for item in results if item["category"] == category]
        breakdown[category] = {
            "count": len(items),
            **{metric: _average(items, metric) for metric in METRICS},
        }
    return {
        "count": len(results),
        **{metric: _average(results, metric) for metric in METRICS},
        "per_category": breakdown,
    }


def _print_summary(summary: dict[str, Any]) -> None:
    columns = ("Category", "N", *METRICS)
    rows = [
        ("overall", summary["count"], *(summary[metric] for metric in METRICS)),
        *(
            (
                category,
                values["count"],
                *(values[metric] for metric in METRICS),
            )
            for category, values in summary["per_category"].items()
        ),
    ]
    widths = [max(len(columns[0]), *(len(str(row[0])) for row in rows))]
    widths.extend(max(len(name), 7) for name in columns[1:])
    line = " | ".join(name.ljust(widths[index]) for index, name in enumerate(columns))
    separator = "-+-".join("-" * width for width in widths)
    print("\nBaseline RAG evaluation")
    print(line)
    print(separator)
    for row in rows:
        cells = [str(row[0]).ljust(widths[0]), str(row[1]).rjust(widths[1])]
        cells.extend(f"{score:.4f}".rjust(widths[index + 2]) for index, score in enumerate(row[2:]))
        print(" | ".join(cells))


async def run() -> None:
    dataset_path = EVALS_DIR / "golden_dataset.json"
    pdf_path = EVALS_DIR / "sample_notes.pdf"
    output_path = EVALS_DIR / "baseline_results.json"
    results: list[dict[str, Any]] = []
    try:
        delete_room(ROOM_ID)
        dataset_bytes = dataset_path.read_bytes()
        cases = json.loads(dataset_bytes)
        category_counts = {
            category: sum(case["category"] == category for case in cases)
            for category in ("factual", "multi_hop", "out_of_context")
        }
        if len(cases) != 25 or category_counts != {
            "factual": 12,
            "multi_hop": 8,
            "out_of_context": 5,
        }:
            raise ValueError(f"Unexpected golden dataset size or category counts: {category_counts}")
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is required to run the baseline evaluator")
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Evaluation handout not found: {pdf_path}")

        dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
        pdf_sha256 = _file_sha256(pdf_path)
        if output_path.is_file():
            saved = json.loads(output_path.read_text(encoding="utf-8"))
            if (
                saved.get("dataset_sha256") != dataset_sha256
                or saved.get("pdf_sha256") != pdf_sha256
            ):
                raise ValueError("Existing baseline results do not match the current PDF and dataset")
            results = saved.get("results", [])
            completed_ids = {item["id"] for item in results}
            if len(completed_ids) != len(results) or not completed_ids.issubset(
                {case["id"] for case in cases}
            ):
                raise ValueError("Results file contains invalid or duplicate case IDs")
            print(f"Resuming from {len(results)} previously completed questions")

        judges: list[tuple[str, ChatGroq, Any]] = []
        for model_name in JUDGE_MODELS:
            try:
                judge = ChatGroq(
                    model=model_name,
                    groq_api_key=GROQ_API_KEY,
                    temperature=0.0,
                )
            except Exception:
                print(f"Could not initialize judge model {model_name}; trying the next Groq judge.")
                continue
            try:
                structured_judge = judge.with_structured_output(JudgeScore)
            except Exception:
                print(f"Structured output unavailable for {model_name}; strict JSON fallback enabled.")
                structured_judge = None
            judges.append((model_name, judge, structured_judge))
        if not judges:
            raise RuntimeError("Could not initialize any configured Groq judge model")

        with pdf_path.open("rb") as source_file:
            upload = UploadFile(filename=pdf_path.name, file=io.BytesIO(source_file.read()))
        try:
            filename, chunk_count = await ingest(ROOM_ID, DOCUMENT_ID, upload)
        finally:
            await upload.close()
        print(f"Ingested {filename}: {chunk_count} chunks")
        vector_store = _vector_store(ROOM_ID)

        completed_ids = {item["id"] for item in results}
        for index, case in enumerate(cases, start=1):
            if case["id"] in completed_ids:
                continue
            question = case["question"]
            documents = vector_store.similarity_search(question, k=5)
            retrieved_chunks = [
                {
                    "rank": rank,
                    "page": int(document.metadata.get("page", 1)),
                    "text": document.page_content,
                }
                for rank, document in enumerate(documents, start=1)
            ]

            streamed_answer, sources = await _collect_stream_answer(question)

            score, judge_model = _judge_score(
                judges=judges,
                case=case,
                retrieved_chunks=retrieved_chunks,
                streamed_answer=streamed_answer,
                sources=sources,
            )
            result = {
                **case,
                "retrieved_chunks": retrieved_chunks,
                "sources": sources,
                "answer": streamed_answer,
                "judge_model": judge_model,
                "scores": score.model_dump(),
            }
            results.append(result)
            completed_ids.add(case["id"])
            _save_results(
                output_path,
                results,
                complete=False,
                dataset_sha256=dataset_sha256,
                pdf_sha256=pdf_sha256,
            )
            print(f"[{index:02d}/{len(cases):02d}] {case['id']} scored")
            if len(completed_ids) < len(cases):
                await asyncio.sleep(10)

        summary = _summarize(results)
        _save_results(
            output_path,
            results,
            complete=True,
            dataset_sha256=dataset_sha256,
            pdf_sha256=pdf_sha256,
        )
        _print_summary(summary)
        print(f"\nSaved per-question results to {output_path}")
    finally:
        delete_room(ROOM_ID)
        print(f"Deleted temporary Chroma collection {ROOM_ID}")


if __name__ == "__main__":
    asyncio.run(run())
