import asyncio
import io
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import UploadFile

REPO_DIR = Path(__file__).resolve().parents[1]
SERVICE_DIR = REPO_DIR / "ai-service"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))
load_dotenv(SERVICE_DIR / ".env")
load_dotenv(REPO_DIR / "server" / ".env", override=False)

from app import rag
from app.config import GROQ_API_KEY
from app.memory import evict_room, remember_turn
from evals import run_memory_eval as memory_eval


EVALS_DIR = Path(__file__).resolve().parent
SINGLE_PATH = EVALS_DIR / "golden_dataset.json"
CHAIN_PATH = EVALS_DIR / "memory_chain_dataset.json"
PDF_PATH = EVALS_DIR / "sample_notes.pdf"
BASELINE_PATH = EVALS_DIR / "baseline_results.json"
POST_PATH = EVALS_DIR / "post_hardening_results.json"
OUTPUT_PATH = EVALS_DIR / "hybrid_calibrated_results.json"
EXPECTED_BASELINE_SHA256 = (
    "965b9e7f0e7aba9a3ffb3cc348a2ad7aa9c50f6078d928b9bdfe851af096a824"
)
SECONDS_BETWEEN_LLM_CALLS = 12


class Pacer:
    def __init__(self) -> None:
        self.last = 0.0

    async def wait(self) -> None:
        delay = SECONDS_BETWEEN_LLM_CALLS - (time.monotonic() - self.last)
        if delay > 0:
            await asyncio.sleep(delay)
        self.last = time.monotonic()

    def wait_sync(self) -> None:
        delay = SECONDS_BETWEEN_LLM_CALLS - (time.monotonic() - self.last)
        if delay > 0:
            time.sleep(delay)
        self.last = time.monotonic()


def _sha256(path: Path) -> bytes:
    return path.read_bytes()


def _save(
    single_results: list[dict[str, Any]],
    chain_results: list[dict[str, Any]],
    complete: bool,
    dataset_hash: str,
    chain_hash: str,
    pdf_hash: str,
    baseline_hash: str,
) -> dict[str, Any]:
    all_results = single_results + chain_results
    gaps = []
    for item in all_results:
        for metric in memory_eval.METRICS:
            if item["scores"][metric] < 1.0:
                gaps.append({
                    "id": item["id"],
                    "metric": metric,
                    "score": item["scores"][metric],
                    "reasoning": item["scores"].get("reasoning"),
                    "retrieval_diagnostics": item.get("retrieval_diagnostics"),
                })
    payload = {
        "complete": complete,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "answer_model": memory_eval.ANSWER_MODEL,
        "judge_models": list(memory_eval.JUDGE_MODELS),
        "metrics": list(memory_eval.METRICS),
        "retrieval": {
            "method": "dense_chroma_plus_bm25_rrf",
            "dense_k": 10,
            "rrf_constant": 60,
            "rag_max_distance": rag.RAG_MAX_DISTANCE,
            "rag_max_chunks": rag.RAG_MAX_CHUNKS,
            "distance_metric": "squared_l2",
            "seconds_between_llm_calls": SECONDS_BETWEEN_LLM_CALLS,
        },
        "datasets": {
            "single_turn_sha256": dataset_hash,
            "multi_turn_chain_sha256": chain_hash,
            "sample_pdf_sha256": pdf_hash,
            "baseline_results_sha256": baseline_hash,
            "post_hardening_results_sha256": memory_eval._sha256(POST_PATH.read_bytes()),
        },
        "summary": memory_eval._summary(all_results),
        "single_turn_results": single_results,
        "multi_turn_results": chain_results,
        "metric_gap_breakdown": gaps,
        "single_turn_comparison": (
            memory_eval._comparison(single_results, BASELINE_PATH)
            if len(single_results) == 25
            else None
        ),
    }
    temporary_path = OUTPUT_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(OUTPUT_PATH)
    return payload


def _load_checkpoint(
    dataset_hash: str,
    chain_hash: str,
    pdf_hash: str,
    baseline_hash: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not OUTPUT_PATH.exists():
        return [], []
    data = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    expected = {
        "single_turn_sha256": dataset_hash,
        "multi_turn_chain_sha256": chain_hash,
        "sample_pdf_sha256": pdf_hash,
        "baseline_results_sha256": baseline_hash,
        "post_hardening_results_sha256": memory_eval._sha256(POST_PATH.read_bytes()),
    }
    if data.get("datasets") != expected:
        raise ValueError("Existing hybrid checkpoint does not match evaluation inputs")
    single = data.get("single_turn_results", [])
    chain = data.get("multi_turn_results", [])
    if len({item["id"] for item in single}) != len(single):
        raise ValueError("Hybrid checkpoint has duplicate single-turn IDs")
    if len({item["id"] for item in chain}) != len(chain):
        raise ValueError("Hybrid checkpoint has duplicate multi-turn IDs")
    print(
        f"Resuming from {len(single)} single-turn and "
        f"{len(chain)} multi-turn results"
    )
    return single, chain


async def run() -> None:
    baseline_hash = memory_eval._sha256(BASELINE_PATH.read_bytes())
    if baseline_hash != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Baseline hash mismatch; refusing live evaluation")

    single_bytes = SINGLE_PATH.read_bytes()
    chain_bytes = CHAIN_PATH.read_bytes()
    pdf_bytes = PDF_PATH.read_bytes()
    single_cases = json.loads(single_bytes)
    chain_cases = json.loads(chain_bytes)
    if len(single_cases) != 25 or len(chain_cases) != 14:
        raise ValueError("Golden dataset counts changed")
    if not POST_PATH.is_file():
        raise ValueError("Post-hardening comparison input is missing")

    dataset_hash = memory_eval._sha256(single_bytes)
    chain_hash = memory_eval._sha256(chain_bytes)
    pdf_hash = memory_eval._sha256(pdf_bytes)
    single_results, chain_results = _load_checkpoint(
        dataset_hash,
        chain_hash,
        pdf_hash,
        baseline_hash,
    )
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required")

    run_id = uuid.uuid4().hex[:12]
    vector_room_id = f"hybrid_eval_{run_id}"
    original_vector_room_id = memory_eval.VECTOR_ROOM_ID
    memory_eval.VECTOR_ROOM_ID = vector_room_id
    pacer = Pacer()
    latest_diagnostics: dict[str, Any] | None = None
    database: memory_eval.EvaluationDatabase | None = None
    temporary_room_ids: list[str] = []

    original_retrieve = memory_eval._retrieve
    original_reformulate = memory_eval._reformulate
    original_stream = memory_eval._stream_with_retry
    original_judge = memory_eval._judge_score
    original_score_case = memory_eval._score_case

    def hybrid_retrieve(query: str) -> list[dict[str, Any]]:
        nonlocal latest_diagnostics
        documents, info = rag._hybrid_retrieve(
            vector_room_id,
            query,
            dense_k=20,
        )
        latest_diagnostics = info["retrieval_diagnostics"]
        return [
            {
                "rank": rank,
                "page": int(document.metadata.get("page", 1)),
                "text": document.page_content,
                "squared_l2_distance": next(
                    (
                        entry["squared_l2_distance"]
                        for entry in latest_diagnostics["dense_results"]
                        if entry["page"] == int(document.metadata.get("page", 1))
                    ),
                    None,
                ),
            }
            for rank, document in enumerate(documents, start=1)
        ]

    async def paced_reformulate(question: str, history: list[dict[str, str]]) -> str:
        await pacer.wait()
        return await original_reformulate(question, history)

    async def paced_stream(
        room_id: str,
        question: str,
        retrieval_query: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        nonlocal latest_diagnostics
        await pacer.wait()
        answer_parts = []
        sources = []
        async for event in rag.stream_answer(
            room_id,
            question,
            retrieval_room_id=vector_room_id,
            retrieval_query=retrieval_query,
        ):
            if event.get("type") == "token" and isinstance(event.get("text"), str):
                answer_parts.append(event["text"])
            elif event.get("type") == "sources" and isinstance(event.get("sources"), list):
                sources.extend(event["sources"])
            elif event.get("type") == "retrieval":
                nonlocal_latest = event.get("retrieval")
                if isinstance(nonlocal_latest, dict):
                    latest_diagnostics = nonlocal_latest
        return "".join(answer_parts), sources

    def paced_judge(*args: Any, **kwargs: Any) -> Any:
        pacer.wait_sync()
        return original_judge(*args, **kwargs)

    async def score_case(
        case: dict[str, Any],
        room_id: str,
        history: list[dict[str, str]],
        judges: list[tuple[str, Any, Any]],
        suite: str,
    ) -> dict[str, Any]:
        result = await original_score_case(
            case,
            room_id,
            history,
            judges,
            suite,
        )
        result["retrieval_diagnostics"] = latest_diagnostics
        return result

    memory_eval._retrieve = hybrid_retrieve
    memory_eval._reformulate = paced_reformulate
    memory_eval._stream_with_retry = paced_stream
    memory_eval._judge_score = paced_judge
    memory_eval._score_case = score_case

    try:
        judges = memory_eval._judge_clients()
        database = memory_eval.EvaluationDatabase()
        upload = UploadFile(filename=PDF_PATH.name, file=io.BytesIO(pdf_bytes))
        try:
            _, chunk_count = await rag.ingest(
                vector_room_id,
                f"hybrid_{run_id}",
                upload,
            )
        finally:
            await upload.close()
        print(f"Ingested {chunk_count} chunks for live hybrid evaluation")

        single_by_id = {item["id"]: item for item in single_results}
        for index, case in enumerate(single_cases, start=1):
            if case["id"] in single_by_id:
                continue
            room_id = f"hybrid_single_{run_id}_{case['id']}"
            evict_room(room_id)
            result = await memory_eval._score_case(
                case,
                room_id,
                [],
                judges,
                "single_turn",
            )
            single_results.append(result)
            single_by_id[case["id"]] = result
            _save(
                single_results,
                chain_results,
                False,
                dataset_hash,
                chain_hash,
                pdf_hash,
                baseline_hash,
            )
            print(f"[hybrid single {index:02d}/{len(single_cases):02d}] {case['id']} scored")

        grouped: dict[str, list[dict[str, Any]]] = {}
        for case in chain_cases:
            grouped.setdefault(case["chain_id"], []).append(case)
        chain_by_id = {item["id"]: item for item in chain_results}

        for chain_id, cases in grouped.items():
            cases.sort(key=lambda item: item["turn_index"])
            room_id = f"hybrid_chain_{run_id}_{chain_id}"
            database.create_room(room_id)
            temporary_room_ids.append(room_id)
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
                history = await memory_eval.get_recent_turns(room_id)
                if len(history) != len(case["prior_turns"]):
                    raise RuntimeError(
                        f"Hydrated history mismatch for {case['id']}"
                    )
                database.add_message(room_id, "USER", case["question"])
                result = await memory_eval._score_case(
                    case,
                    room_id,
                    history,
                    judges,
                    "multi_turn_chain",
                )
                database.add_message(room_id, "ASSISTANT", result["answer"])
                remember_turn(room_id, case["question"], result["answer"])
                chain_results.append(result)
                chain_by_id[case["id"]] = result
                _save(
                    single_results,
                    chain_results,
                    False,
                    dataset_hash,
                    chain_hash,
                    pdf_hash,
                    baseline_hash,
                )
                print(
                    f"[hybrid chain {chain_id} turn {index}/{len(cases)}] "
                    f"{case['id']} scored"
                )

        if len(single_results) != 25 or len(chain_results) != 14:
            raise RuntimeError("Live hybrid evaluation is incomplete")
        payload = _save(
            single_results,
            chain_results,
            True,
            dataset_hash,
            chain_hash,
            pdf_hash,
            baseline_hash,
        )
        print("\nLive hybrid calibrated RAG evaluation")
        print(json.dumps(payload["summary"], indent=2))
        print(f"\nSaved complete results to {OUTPUT_PATH}")
    finally:
        for room_id in temporary_room_ids:
            evict_room(room_id)
        try:
            if database is not None:
                database.close()
        finally:
            try:
                rag.delete_room(vector_room_id)
            finally:
                memory_eval.VECTOR_ROOM_ID = original_vector_room_id
                memory_eval._retrieve = original_retrieve
                memory_eval._reformulate = original_reformulate
                memory_eval._stream_with_retry = original_stream
                memory_eval._judge_score = original_judge
                memory_eval._score_case = original_score_case
                print("Cleaned temporary hybrid evaluation rooms and collection")

    if memory_eval._sha256(BASELINE_PATH.read_bytes()) != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Baseline changed during live evaluation")


if __name__ == "__main__":
    asyncio.run(run())
