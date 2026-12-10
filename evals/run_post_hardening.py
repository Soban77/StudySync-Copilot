import asyncio
import io
import json
import math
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
from app.memory import evict_room, get_recent_turns, remember_turn
from evals import run_memory_eval as memory_eval

EVALS_DIR = Path(__file__).resolve().parent
SINGLE_PATH = EVALS_DIR / "golden_dataset.json"
CHAIN_PATH = EVALS_DIR / "memory_chain_dataset.json"
PDF_PATH = EVALS_DIR / "sample_notes.pdf"
BASELINE_PATH = EVALS_DIR / "baseline_results.json"
OUTPUT_PATH = EVALS_DIR / "post_hardening_results.json"
EXPECTED_BASELINE_SHA256 = "965b9e7f0e7aba9a3ffb3cc348a2ad7aa9c50f6078d928b9bdfe851af096a824"
MIN_SECONDS_BETWEEN_LLM_CALLS = 35
METRICS = memory_eval.METRICS


class CallPacer:
    def __init__(self) -> None:
        self.last_started = 0.0

    def wait(self) -> None:
        delay = MIN_SECONDS_BETWEEN_LLM_CALLS - (time.monotonic() - self.last_started)
        if delay > 0:
            time.sleep(delay)
        self.last_started = time.monotonic()

    async def wait_async(self) -> None:
        delay = MIN_SECONDS_BETWEEN_LLM_CALLS - (time.monotonic() - self.last_started)
        if delay > 0:
            await asyncio.sleep(delay)
        self.last_started = time.monotonic()


def _gap_root_cause(item: dict[str, Any], metric: str) -> str:
    diagnostics = item.get("retrieval_diagnostics", {})
    expected_pages = set(item.get("expected_pages", []))
    retrieved_pages = {
        chunk["page"]
        for chunk in item.get("retrieved_chunks", [])
        if chunk.get("page") is not None
    }
    if item.get("is_out_of_context") and metric in {
        "context_precision",
        "context_recall",
    }:
        return (
            "The out-of-context query has no expected evidence pages, but chunks were "
            "still admitted under RAG_MAX_DISTANCE; the threshold did not trigger early "
            "abstention, so irrelevant retrieved context lowered the judge score."
        )
    if metric == "context_precision":
        return (
            "Judge found at least one retrieved chunk irrelevant; inspect top-k and the "
            "distance threshold together because distance alone does not measure relevance."
        )
    if metric == "context_recall":
        missing_pages = sorted(expected_pages - retrieved_pages)
        if missing_pages:
            return (
                f"Expected support page(s) {missing_pages} were not retrieved; likely a "
                "top-k or distance-threshold retrieval gap."
            )
        return (
            "Expected pages were present, but the judge found incomplete evidence coverage; "
            "likely chunk coverage, ranking, or query formulation."
        )
    if metric == "faithfulness":
        return (
            "Judge found answer content not fully supported by the retrieved passages; "
            "review grounding/prompt behavior and the judge reasoning."
        )
    return (
        "Judge found the answer incomplete or incorrect against the reference; review "
        "retrieval coverage, answer grounding, and the judge reasoning."
    )


def _metric_gap_breakdown(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    gaps = []
    for item in results:
        for metric in METRICS:
            score = item["scores"][metric]
            if score >= 1.0:
                continue
            diagnostics = item.get("retrieval_diagnostics", {})
            gaps.append({
                "id": item["id"],
                "suite": item.get("suite"),
                "category": item["category"],
                "metric": metric,
                "score": score,
                "retrieved_l2_distances": diagnostics.get("squared_l2_distances", []),
                "filtered_chunk_count": diagnostics.get("filtered_chunk_count"),
                "early_abstention_fired": diagnostics.get("early_abstention_fired"),
                "judge_reasoning": item["scores"].get("reasoning"),
                "root_cause": _gap_root_cause(item, metric),
            })
    return gaps


def _distance_calibration_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    groups = {
        "single_turn_factual": [
            item for item in results
            if item.get("suite") == "single_turn" and item["category"] == "factual"
        ],
        "single_turn_multi_hop": [
            item for item in results
            if item.get("suite") == "single_turn" and item["category"] == "multi_hop"
        ],
        "single_turn_out_of_context": [
            item for item in results
            if item.get("suite") == "single_turn" and item["is_out_of_context"]
        ],
        "multi_turn_in_context": [
            item for item in results
            if item.get("suite") == "multi_turn_chain" and not item["is_out_of_context"]
        ],
        "multi_turn_out_of_context": [
            item for item in results
            if item.get("suite") == "multi_turn_chain" and item["is_out_of_context"]
        ],
    }
    summary = {}
    for name, items in groups.items():
        top_distances = [
            item["retrieval_diagnostics"]["squared_l2_distances"][0]["squared_l2_distance"]
            for item in items
            if item["retrieval_diagnostics"]["squared_l2_distances"]
        ]
        summary[name] = {
            "count": len(items),
            "top1_distance_min": round(min(top_distances), 4) if top_distances else None,
            "top1_distance_mean": (
                round(sum(top_distances) / len(top_distances), 4) if top_distances else None
            ),
            "top1_distance_max": round(max(top_distances), 4) if top_distances else None,
            "early_abstention_count": sum(
                item["retrieval_diagnostics"]["early_abstention_fired"] for item in items
            ),
        }
    return summary


def _save_results(
    single_results: list[dict[str, Any]],
    chain_results: list[dict[str, Any]],
    complete: bool,
    dataset_hash: str,
    chain_hash: str,
    pdf_hash: str,
    baseline_hash: str,
) -> dict[str, Any]:
    all_results = single_results + chain_results
    payload = {
        "complete": complete,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "answer_model": memory_eval.ANSWER_MODEL,
        "judge_models": list(memory_eval.JUDGE_MODELS),
        "metrics": list(METRICS),
        "retrieval": {
            "method": "similarity_search_with_score",
            "k": 5,
            "distance_metric": "squared_l2",
            "rag_max_distance": rag.RAG_MAX_DISTANCE,
            "minimum_seconds_between_llm_calls": MIN_SECONDS_BETWEEN_LLM_CALLS,
        },
        "datasets": {
            "single_turn_sha256": dataset_hash,
            "multi_turn_chain_sha256": chain_hash,
            "sample_pdf_sha256": pdf_hash,
            "baseline_results_sha256": baseline_hash,
        },
        "summary": memory_eval._summary(all_results),
        "distance_calibration": _distance_calibration_summary(all_results),
        "single_turn_results": single_results,
        "multi_turn_results": chain_results,
        "metric_gap_breakdown": _metric_gap_breakdown(all_results),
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
    expected_hashes = {
        "single_turn_sha256": dataset_hash,
        "multi_turn_chain_sha256": chain_hash,
        "sample_pdf_sha256": pdf_hash,
        "baseline_results_sha256": baseline_hash,
    }
    if data.get("datasets") != expected_hashes:
        raise ValueError("Existing post-hardening results do not match evaluation inputs")
    single_results = data.get("single_turn_results", [])
    chain_results = data.get("multi_turn_results", [])
    if len({item["id"] for item in single_results}) != len(single_results):
        raise ValueError("Post-hardening results contain duplicate single-turn IDs")
    if len({item["id"] for item in chain_results}) != len(chain_results):
        raise ValueError("Post-hardening results contain duplicate multi-turn IDs")
    print(
        f"Resuming from {len(single_results)} single-turn and "
        f"{len(chain_results)} multi-turn results"
    )
    return single_results, chain_results


def _validate_datasets(
    single_cases: list[dict[str, Any]],
    chain_cases: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    if len(single_cases) != 25:
        raise ValueError(f"Expected 25 single-turn cases, found {len(single_cases)}")
    if len(chain_cases) != 14:
        raise ValueError(f"Expected 14 multi-turn cases, found {len(chain_cases)}")
    if any(case.get("category") != "multi_turn_chain" for case in chain_cases):
        raise ValueError("Every multi-turn case must use category 'multi_turn_chain'")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for case in chain_cases:
        grouped.setdefault(case["chain_id"], []).append(case)
    for chain_id, cases in grouped.items():
        cases.sort(key=lambda item: item["turn_index"])
        for index, case in enumerate(cases):
            expected_prior = [
                {"user": prior["question"], "assistant": prior["expected_answer"]}
                for prior in cases[:index]
            ]
            if case["turn_index"] != index + 1 or case["prior_turns"] != expected_prior:
                raise ValueError(
                    f"Conversation chain {chain_id} has inconsistent prior turns "
                    f"at turn {case['turn_index']}"
                )
    return grouped


async def run() -> None:
    baseline_hash = memory_eval._sha256(BASELINE_PATH.read_bytes())
    if baseline_hash != EXPECTED_BASELINE_SHA256:
        raise RuntimeError(
            "Frozen baseline hash mismatch; refusing to run or write results."
        )

    single_bytes = SINGLE_PATH.read_bytes()
    chain_bytes = CHAIN_PATH.read_bytes()
    single_cases = json.loads(single_bytes)
    chain_cases = json.loads(chain_bytes)
    chain_groups = _validate_datasets(single_cases, chain_cases)
    pdf_bytes = PDF_PATH.read_bytes()
    dataset_hash = memory_eval._sha256(single_bytes)
    chain_hash = memory_eval._sha256(chain_bytes)
    pdf_hash = memory_eval._sha256(pdf_bytes)

    single_results, chain_results = _load_checkpoint(
        dataset_hash, chain_hash, pdf_hash, baseline_hash
    )
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required for the evaluation")
    if len(single_results) + len(chain_results) > len(single_cases) + len(chain_cases):
        raise ValueError("Checkpoint has more results than the evaluation datasets")

    run_id = uuid.uuid4().hex[:12]
    vector_room_id = f"post_hardening_{run_id}"
    original_vector_room_id = memory_eval.VECTOR_ROOM_ID
    memory_eval.VECTOR_ROOM_ID = vector_room_id
    database: memory_eval.EvaluationDatabase | None = None
    temporary_room_ids: list[str] = []
    original_retrieve = memory_eval._retrieve
    original_score_case = memory_eval._score_case
    original_reformulate = memory_eval._reformulate
    original_stream = memory_eval._stream_with_retry
    original_judge = memory_eval._judge_score
    pacer = CallPacer()
    latest_diagnostics: list[dict[str, Any]] = []

    def retrieve_with_distances(query: str) -> list[dict[str, Any]]:
        scored = rag._vector_store(vector_room_id).similarity_search_with_score(query, k=5)
        chunks = []
        distances = []
        filtered_count = 0
        for rank, (document, raw_distance) in enumerate(scored, start=1):
            distance = float(raw_distance)
            finite_distance = distance if math.isfinite(distance) else None
            accepted = math.isfinite(distance) and distance <= rag.RAG_MAX_DISTANCE
            filtered_count += int(accepted)
            distances.append({
                "rank": rank,
                "page": int(document.metadata.get("page", 1)),
                "squared_l2_distance": finite_distance,
                "within_rag_max_distance": accepted,
            })
            chunks.append({
                "rank": rank,
                "page": int(document.metadata.get("page", 1)),
                "text": document.page_content,
                "squared_l2_distance": finite_distance,
            })
        latest_diagnostics.append({
            "retrieval_query": query,
            "rag_max_distance": rag.RAG_MAX_DISTANCE,
            "retrieved_chunk_count": len(scored),
            "filtered_chunk_count": filtered_count,
            "early_abstention_fired": filtered_count == 0,
            "squared_l2_distances": distances,
        })
        return chunks

    async def score_with_diagnostics(
        case: dict[str, Any],
        room_id: str,
        history: list[dict[str, str]],
        judges: list[tuple[str, Any, Any]],
        suite: str,
    ) -> dict[str, Any]:
        before = len(latest_diagnostics)
        result = await original_score_case(case, room_id, history, judges, suite)
        if len(latest_diagnostics) != before + 1:
            raise RuntimeError(f"Retrieval diagnostics missing for {case['id']}")
        result["retrieval_diagnostics"] = latest_diagnostics[-1]
        return result

    async def paced_reformulate(
        question: str,
        history: list[dict[str, str]],
    ) -> str:
        await pacer.wait_async()
        return await original_reformulate(question, history)

    async def paced_stream(
        room_id: str,
        question: str,
        retrieval_query: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        await pacer.wait_async()
        return await original_stream(room_id, question, retrieval_query)

    def paced_judge(*args: Any, **kwargs: Any) -> Any:
        pacer.wait()
        return original_judge(*args, **kwargs)

    memory_eval._retrieve = retrieve_with_distances
    memory_eval._score_case = score_with_diagnostics
    memory_eval._reformulate = paced_reformulate
    memory_eval._stream_with_retry = paced_stream
    memory_eval._judge_score = paced_judge

    try:
        judges = memory_eval._judge_clients()
        database = memory_eval.EvaluationDatabase()
        upload = UploadFile(filename=PDF_PATH.name, file=io.BytesIO(pdf_bytes))
        try:
            filename, chunk_count = await rag.ingest(
                vector_room_id, f"post_hardening_{run_id}", upload
            )
        finally:
            await upload.close()
        print(f"Ingested {filename}: {chunk_count} chunks into temporary collection")

        single_by_id = {item["id"]: item for item in single_results}
        for index, case in enumerate(single_cases, start=1):
            if case["id"] in single_by_id:
                continue
            room_id = f"post_single_{run_id}_{case['id']}"
            evict_room(room_id)
            history = await get_recent_turns(room_id)
            if history:
                raise RuntimeError(f"Single-turn evaluation room is not empty: {room_id}")
            result = await memory_eval._score_case(
                case, room_id, history, judges, "single_turn"
            )
            single_results.append(result)
            single_by_id[case["id"]] = result
            _save_results(
                single_results, chain_results, False,
                dataset_hash, chain_hash, pdf_hash, baseline_hash,
            )
            print(f"[single {index:02d}/{len(single_cases):02d}] {case['id']} scored")

        chain_by_id = {item["id"]: item for item in chain_results}
        for chain_id, cases in chain_groups.items():
            room_id = f"post_chain_{run_id}_{chain_id}"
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
                history = await get_recent_turns(room_id)
                if len(history) != len(case["prior_turns"]):
                    raise RuntimeError(
                        f"Expected {len(case['prior_turns'])} hydrated turns for "
                        f"{case['id']}, found {len(history)}"
                    )
                if history and history[-1]["user"] != case["prior_turns"][-1]["user"]:
                    raise RuntimeError(f"PostgreSQL history does not match {case['id']}")

                database.add_message(room_id, "USER", case["question"])
                result = await memory_eval._score_case(
                    case, room_id, history, judges, "multi_turn_chain"
                )
                database.add_message(room_id, "ASSISTANT", result["answer"])
                remember_turn(room_id, case["question"], result["answer"])
                result["cache_miss_hydration"] = case["turn_index"] > 1
                chain_results.append(result)
                chain_by_id[case["id"]] = result
                _save_results(
                    single_results, chain_results, False,
                    dataset_hash, chain_hash, pdf_hash, baseline_hash,
                )
                print(
                    f"[chain {chain_id} turn {index}/{len(cases)}] "
                    f"{case['id']} scored"
                )

        if len(single_results) != 25 or len(chain_results) != 14:
            raise RuntimeError(
                f"Incomplete evaluation: {len(single_results)} single-turn, "
                f"{len(chain_results)} multi-turn results"
            )
        payload = _save_results(
            single_results, chain_results, True,
            dataset_hash, chain_hash, pdf_hash, baseline_hash,
        )
        print("\nPost-hardening RAG evaluation")
        print(json.dumps(payload["summary"], indent=2))
        print(f"\nSaved complete results to {OUTPUT_PATH}")
        print(f"Metric gaps recorded: {len(payload['metric_gap_breakdown'])}")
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
                memory_eval._retrieve = original_retrieve
                memory_eval._score_case = original_score_case
                memory_eval._reformulate = original_reformulate
                memory_eval._stream_with_retry = original_stream
                memory_eval._judge_score = original_judge
                memory_eval.VECTOR_ROOM_ID = original_vector_room_id
                print("Removed temporary evaluation rooms and vector collection")

    final_baseline_hash = memory_eval._sha256(BASELINE_PATH.read_bytes())
    if final_baseline_hash != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Frozen baseline hash changed during evaluation")


if __name__ == "__main__":
    asyncio.run(run())
