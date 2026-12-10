import asyncio
import hashlib
import io
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import UploadFile
from langchain_groq import ChatGroq

REPO_DIR = Path(__file__).resolve().parents[1]
SERVICE_DIR = REPO_DIR / "ai-service"
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))
load_dotenv(SERVICE_DIR / ".env")
load_dotenv(REPO_DIR / "server" / ".env", override=False)

from app.config import DATABASE_URL, GROQ_API_KEY
from app.memory import evict_room, get_recent_turns, remember_turn
from app.postgres import connect_postgres
from app.rag import _standalone_query, _vector_store, delete_room, ingest, stream_answer
from evals.run_baseline import (
    ANSWER_MODEL,
    JUDGE_MODELS,
    METRICS,
    JudgeScore,
    _is_rate_limit_error,
    _judge_score,
    _rate_limit_delay_seconds,
)


EVALS_DIR = Path(__file__).resolve().parent
VECTOR_ROOM_ID = "memory_eval_room"
DOCUMENT_ID = "memory_eval_document"
PACED_CASE_DELAY_SECONDS = 10
MAX_RATE_LIMIT_RETRIES = 5


class EvaluationDatabase:
    def __init__(self) -> None:
        if not DATABASE_URL:
            raise RuntimeError("DATABASE_URL is required for memory evaluation")
        self._connection = connect_postgres()
        self._connection.autocommit = True
        self.room_ids: list[str] = []

    def create_room(self, room_id: str) -> None:
        self._connection.execute(
            'INSERT INTO "Room" ("id", "name") VALUES (%s, %s)',
            (room_id, f"Memory evaluation {room_id[-12:]}"),
        )
        self.room_ids.append(room_id)

    def clear_messages(self, room_id: str) -> None:
        self._connection.execute('DELETE FROM "Message" WHERE "roomId" = %s', (room_id,))

    def add_message(self, room_id: str, role: str, content: str) -> None:
        self._connection.execute(
            """
            INSERT INTO "Message" ("id", content, "userId", "roomId", role, message_type)
            VALUES (%s, %s, NULL, %s, %s::"MessageRole", 'RAG'::"MessageType")
            """,
            (f"memory-eval-{uuid.uuid4().hex}", content, room_id, role),
        )

    def close(self) -> None:
        try:
            if self.room_ids:
                self._connection.execute(
                    'DELETE FROM "Room" WHERE "id" = ANY(%s)',
                    (self.room_ids,),
                )
        finally:
            self._connection.close()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    categories = ("factual", "multi_hop", "out_of_context", "multi_turn_chain")

    def metrics(items: list[dict[str, Any]]) -> dict[str, float]:
        return {
            metric: round(
                sum(item["scores"][metric] for item in items) / len(items), 4
            )
            if items
            else 0.0
            for metric in METRICS
        }

    category_results = {
        category: [
            item for item in results if item["category"] == category
        ]
        for category in categories
    }
    chain_results = category_results["multi_turn_chain"]
    category_results["multi_turn_in_context"] = [
        item for item in chain_results if not item["is_out_of_context"]
    ]
    category_results["multi_turn_out_of_context"] = [
        item for item in chain_results if item["is_out_of_context"]
    ]
    return {
        "count": len(results),
        **metrics(results),
        "per_category": {
            category: {"count": len(items), **metrics(items)}
            for category, items in category_results.items()
        },
    }


def _comparison(
    memory_results: list[dict[str, Any]],
    baseline_path: Path,
) -> dict[str, Any]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if baseline.get("complete") is not True:
        raise ValueError(f"Baseline results are incomplete: {baseline_path}")
    baseline_by_id = {item["id"]: item for item in baseline["results"]}
    memory_by_id = {item["id"]: item for item in memory_results}
    if len(baseline_by_id) != 25 or not set(baseline_by_id).issubset(memory_by_id):
        raise ValueError("Memory run must include all 25 baseline single-turn cases")

    per_question = []
    for case_id, baseline_item in baseline_by_id.items():
        memory_item = memory_by_id[case_id]
        per_question.append({
            "id": case_id,
            "delta": {
                metric: round(
                    memory_item["scores"][metric] - baseline_item["scores"][metric], 4
                )
                for metric in METRICS
            },
        })

    def average(items: list[dict[str, Any]]) -> dict[str, float]:
        return {
            metric: round(
                sum(item["scores"][metric] for item in items) / len(items), 4
            )
            if items
            else 0.0
            for metric in METRICS
        }

    def comparison(items: list[dict[str, Any]]) -> dict[str, Any]:
        ids = {item["id"] for item in items}
        baseline_items = [item for item in baseline["results"] if item["id"] in ids]
        memory_items = [memory_by_id[item["id"]] for item in baseline_items]
        baseline_scores = average(baseline_items)
        memory_scores = average(memory_items)
        return {
            "baseline": baseline_scores,
            "memory": memory_scores,
            "delta_memory_minus_baseline": {
                metric: round(memory_scores[metric] - baseline_scores[metric], 4)
                for metric in METRICS
            },
        }

    category_deltas = {}
    for category in ("factual", "multi_hop", "out_of_context"):
        ids = {
            item["id"]
            for item in baseline["results"]
            if item["category"] == category
        }
        category_deltas[category] = comparison(
            [item for item in baseline["results"] if item["id"] in ids]
        )
    return {
        "baseline_file": str(baseline_path.resolve().relative_to(REPO_DIR)),
        "baseline_count": len(baseline_by_id),
        "memory_count": 25,
        **comparison(list(baseline_by_id.values())),
        "delta_by_category": category_deltas,
        "per_question": per_question,
    }


def _write_results(
    output_path: Path,
    baseline_results: list[dict[str, Any]],
    chain_results: list[dict[str, Any]],
    complete: bool,
    dataset_hash: str,
    chain_hash: str,
    pdf_hash: str,
    baseline_hash: str,
    baseline_path: Path,
) -> dict[str, Any]:
    all_results = baseline_results + chain_results
    payload = {
        "complete": complete,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "answer_model": ANSWER_MODEL,
        "judge_models": list(JUDGE_MODELS),
        "metrics": list(METRICS),
        "retrieval": {"method": "similarity_search", "k": 5},
        "datasets": {
            "single_turn_sha256": dataset_hash,
            "multi_turn_chain_sha256": chain_hash,
            "sample_pdf_sha256": pdf_hash,
            "baseline_results_sha256": baseline_hash,
        },
        "summary": _summary(all_results),
        "single_turn_comparison": _comparison(
            baseline_results, baseline_path
        ) if len(baseline_results) == 25 else None,
        "baseline_results": baseline_results,
        "chain_results": chain_results,
    }
    temporary_path = output_path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(output_path)
    return payload


async def _reformulate(question: str, history: list[dict[str, str]]) -> str:
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return await _standalone_query(question, history)
        except Exception as error:
            if not _is_rate_limit_error(error) or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            delay = _rate_limit_delay_seconds(error, attempt)
            print(f"Groq rewrite rate limit; retrying in {delay:.0f}s ({attempt + 1}/{MAX_RATE_LIMIT_RETRIES})")
            await asyncio.sleep(delay)
    raise RuntimeError("Question reformulation retry loop ended unexpectedly")


async def _stream_with_retry(
    room_id: str,
    question: str,
    retrieval_query: str,
) -> tuple[str, list[dict[str, Any]]]:
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        answer_parts: list[str] = []
        sources: list[dict[str, Any]] = []
        try:
            async for event in stream_answer(
                room_id,
                question,
                retrieval_room_id=VECTOR_ROOM_ID,
                retrieval_query=retrieval_query,
            ):
                if event.get("type") == "token" and isinstance(event.get("text"), str):
                    answer_parts.append(event["text"])
                elif event.get("type") == "sources" and isinstance(event.get("sources"), list):
                    sources.extend(event["sources"])
            return "".join(answer_parts), sources
        except Exception as error:
            if not _is_rate_limit_error(error) or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            delay = _rate_limit_delay_seconds(error, attempt)
            print(f"Groq answer rate limit; retrying in {delay:.0f}s ({attempt + 1}/{MAX_RATE_LIMIT_RETRIES})")
            await asyncio.sleep(delay)
    raise RuntimeError("Answer retry loop ended unexpectedly")


def _retrieve(question: str) -> list[dict[str, Any]]:
    documents = _vector_store(VECTOR_ROOM_ID).similarity_search(question, k=5)
    return [
        {
            "rank": rank,
            "page": int(document.metadata.get("page", 1)),
            "text": document.page_content,
        }
        for rank, document in enumerate(documents, start=1)
    ]


def _judge_clients() -> list[tuple[str, ChatGroq, Any]]:
    judges = []
    for model_name in JUDGE_MODELS:
        judge = ChatGroq(
            model=model_name,
            groq_api_key=GROQ_API_KEY,
            temperature=0.0,
        )
        try:
            structured = judge.with_structured_output(JudgeScore)
        except Exception:
            print(f"Structured output unavailable for {model_name}; strict JSON fallback enabled.")
            structured = None
        judges.append((model_name, judge, structured))
    return judges


def _load_checkpoint(
    output_path: Path,
    dataset_hash: str,
    chain_hash: str,
    pdf_hash: str,
    baseline_hash: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not output_path.exists():
        return [], []
    data = json.loads(output_path.read_text(encoding="utf-8"))
    expected_hashes = {
        "single_turn_sha256": dataset_hash,
        "multi_turn_chain_sha256": chain_hash,
        "sample_pdf_sha256": pdf_hash,
        "baseline_results_sha256": baseline_hash,
    }
    if data.get("datasets") != expected_hashes:
        raise ValueError("Existing memory checkpoint inputs do not match current evaluation files")
    baseline_results = data.get("baseline_results", [])
    chain_results = data.get("chain_results", [])
    if len({item["id"] for item in baseline_results}) != len(baseline_results):
        raise ValueError("Memory checkpoint contains duplicate single-turn IDs")
    if len({item["id"] for item in chain_results}) != len(chain_results):
        raise ValueError("Memory checkpoint contains duplicate chain IDs")
    print(
        f"Resuming from {len(baseline_results)} single-turn and "
        f"{len(chain_results)} chain results"
    )
    return baseline_results, chain_results


async def _score_case(
    case: dict[str, Any],
    room_id: str,
    history: list[dict[str, str]],
    judges: list[tuple[str, ChatGroq, Any]],
    suite: str,
) -> dict[str, Any]:
    query = await _reformulate(case["question"], history)
    retrieved_chunks = _retrieve(query)
    answer, sources = await _stream_with_retry(room_id, case["question"], query)
    score, judge_model = _judge_score(
        judges=judges,
        case=case,
        retrieved_chunks=retrieved_chunks,
        streamed_answer=answer,
        sources=sources,
    )
    return {
        **case,
        "suite": suite,
        "room_id": room_id,
        "retrieval_query": query,
        "prior_turns_used": history,
        "retrieved_chunks": retrieved_chunks,
        "sources": sources,
        "answer": answer,
        "judge_model": judge_model,
        "scores": score.model_dump(),
    }


async def run() -> None:
    single_path = EVALS_DIR / "golden_dataset.json"
    chain_path = EVALS_DIR / "memory_chain_dataset.json"
    pdf_path = EVALS_DIR / "sample_notes.pdf"
    baseline_path = EVALS_DIR / "baseline_results.json"
    output_path = EVALS_DIR / "memory_results.json"

    database: EvaluationDatabase | None = None
    temporary_room_ids: list[str] = []
    baseline_results: list[dict[str, Any]] = []
    chain_results: list[dict[str, Any]] = []
    try:
        for room_id in (VECTOR_ROOM_ID, "baseline_eval_room"):
            delete_room(room_id)

        single_bytes = single_path.read_bytes()
        chain_bytes = chain_path.read_bytes()
        single_cases = json.loads(single_bytes)
        chain_cases = json.loads(chain_bytes)
        if len(single_cases) != 25:
            raise ValueError("Expected 25 single-turn golden cases")
        if not chain_cases or len({case["chain_id"] for case in chain_cases}) < 6:
            raise ValueError("Expected at least 6 multi-turn conversation chains")
        if any(case.get("category") != "multi_turn_chain" for case in chain_cases):
            raise ValueError("Every memory chain case must use category 'multi_turn_chain'")
        chain_groups: dict[str, list[dict[str, Any]]] = {}
        for case in chain_cases:
            chain_groups.setdefault(case["chain_id"], []).append(case)
        for chain_id, cases in chain_groups.items():
            cases.sort(key=lambda item: item["turn_index"])
            if len(cases) < 2:
                raise ValueError(f"Conversation chain {chain_id} must have at least two turns")
            for index, case in enumerate(cases):
                expected_prior = [
                    {
                        "user": prior["question"],
                        "assistant": prior["expected_answer"],
                    }
                    for prior in cases[:index]
                ]
                if case["turn_index"] != index + 1 or case["prior_turns"] != expected_prior:
                    raise ValueError(
                        f"Conversation chain {chain_id} has inconsistent prior_turns at "
                        f"turn {case['turn_index']}"
                    )
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is required for memory evaluation")
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Sample PDF not found: {pdf_path}")
        if not baseline_path.is_file():
            raise FileNotFoundError(f"Single-turn baseline not found: {baseline_path}")

        dataset_hash = _sha256(single_bytes)
        chain_hash = _sha256(chain_bytes)
        pdf_hash = _sha256(pdf_path.read_bytes())
        baseline_hash = _sha256(baseline_path.read_bytes())
        baseline_results, chain_results = _load_checkpoint(
            output_path, dataset_hash, chain_hash, pdf_hash, baseline_hash
        )

        judges = _judge_clients()
        database = EvaluationDatabase()
        with pdf_path.open("rb") as source_file:
            upload = UploadFile(filename=pdf_path.name, file=io.BytesIO(source_file.read()))
        try:
            filename, chunk_count = await ingest(VECTOR_ROOM_ID, DOCUMENT_ID, upload)
        finally:
            await upload.close()
        print(f"Ingested {filename}: {chunk_count} chunks into {VECTOR_ROOM_ID}")

        baseline_by_id = {item["id"]: item for item in baseline_results}
        for index, case in enumerate(single_cases, start=1):
            if case["id"] in baseline_by_id:
                continue
            room_id = f"memory_single_{case['id']}_{uuid.uuid4().hex[:8]}"
            evict_room(room_id)
            history = await get_recent_turns(room_id)
            if history:
                raise RuntimeError(f"Single-turn test room unexpectedly has history: {room_id}")
            result = await _score_case(
                case, room_id, history, judges, "single_turn"
            )
            baseline_results.append(result)
            baseline_by_id[case["id"]] = result
            evict_room(room_id)
            _write_results(
                output_path,
                baseline_results,
                chain_results,
                False,
                dataset_hash,
                chain_hash,
                pdf_hash,
                baseline_hash,
                baseline_path,
            )
            print(f"[single {index:02d}/{len(single_cases):02d}] {case['id']} scored")
            if len(baseline_results) + len(chain_results) < len(single_cases) + len(chain_cases):
                await asyncio.sleep(PACED_CASE_DELAY_SECONDS)

        chain_by_id = {item["id"]: item for item in chain_results}
        grouped: dict[str, list[dict[str, Any]]] = {}
        for case in chain_cases:
            grouped.setdefault(case["chain_id"], []).append(case)
        run_id = uuid.uuid4().hex[:10]
        for chain_id, cases in grouped.items():
            cases.sort(key=lambda item: item["turn_index"])
            room_id = f"memory_eval_{run_id}_{chain_id}"
            database.create_room(room_id)
            temporary_room_ids.append(room_id)
            database.clear_messages(room_id)
            evict_room(room_id)

            for index, case in enumerate(cases, start=1):
                if case["id"] in chain_by_id:
                    saved = chain_by_id[case["id"]]
                    database.add_message(room_id, "USER", saved["question"])
                    database.add_message(room_id, "ASSISTANT", saved["answer"])
                    remember_turn(room_id, saved["question"], saved["answer"])
                    evict_room(room_id)
                    continue

                if case["turn_index"] > 1:
                    evict_room(room_id)
                history = await get_recent_turns(room_id)
                if len(history) != len(case["prior_turns"]):
                    raise RuntimeError(
                        f"Expected {len(case['prior_turns'])} hydrated turns for {case['id']}, "
                        f"found {len(history)}"
                    )
                if history and history[-1]["user"] != case["prior_turns"][-1]["user"]:
                    raise RuntimeError(f"PostgreSQL history does not match {case['id']}")

                database.add_message(room_id, "USER", case["question"])
                result = await _score_case(
                    case, room_id, history, judges, "multi_turn_chain"
                )
                database.add_message(room_id, "ASSISTANT", result["answer"])
                remember_turn(room_id, case["question"], result["answer"])
                result["cache_miss_hydration"] = case["turn_index"] > 1
                chain_results.append(result)
                chain_by_id[case["id"]] = result
                _write_results(
                    output_path,
                    baseline_results,
                    chain_results,
                    False,
                    dataset_hash,
                    chain_hash,
                    pdf_hash,
                    baseline_hash,
                    baseline_path,
                )
                print(
                    f"[chain {chain_id} turn {index}/{len(cases)}] "
                    f"{case['id']} scored"
                )
                if len(baseline_results) + len(chain_results) < len(single_cases) + len(chain_cases):
                    await asyncio.sleep(PACED_CASE_DELAY_SECONDS)

        all_results = baseline_results + chain_results
        summary = _summary(all_results)
        comparison = _comparison(baseline_results, baseline_path)
        _write_results(
            output_path,
            baseline_results,
            chain_results,
            True,
            dataset_hash,
            chain_hash,
            pdf_hash,
            baseline_hash,
            baseline_path,
        )
        print("\nMemory evaluation")
        print(json.dumps(summary, indent=2))
        print("\nSingle-turn delta (memory - original baseline)")
        print(json.dumps(comparison["delta_memory_minus_baseline"], indent=2))
        print(f"\nSaved results to {output_path}")
    finally:
        for room_id in temporary_room_ids:
            evict_room(room_id)
        try:
            if database is not None:
                database.close()
        finally:
            try:
                delete_room(VECTOR_ROOM_ID)
            finally:
                delete_room("baseline_eval_room")
            print("Deleted temporary Chroma collections memory_eval_room and baseline_eval_room")


if __name__ == "__main__":
    asyncio.run(run())
