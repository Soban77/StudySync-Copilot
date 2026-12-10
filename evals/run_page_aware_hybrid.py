import asyncio
import argparse
import io
import json
import re
import sys
import time
import uuid
from collections import defaultdict, deque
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
SWEEP_PATH = EVALS_DIR / "threshold_sweep_results.json"
HYBRID_PATH = EVALS_DIR / "hybrid_calibrated_results.json"
PAGE_AWARE_PATH = EVALS_DIR / "page_aware_hybrid_results.json"
OUTPUT_PATH = EVALS_DIR / "page_aware_hybrid_results.json"
EXPECTED_BASELINE_SHA256 = (
    "965b9e7f0e7aba9a3ffb3cc348a2ad7aa9c50f6078d928b9bdfe851af096a824"
)
FROZEN_INPUTS = (
    BASELINE_PATH,
    POST_PATH,
    SWEEP_PATH,
    HYBRID_PATH,
    PAGE_AWARE_PATH,
)
SECONDS_BETWEEN_LLM_CALLS = 25
MAX_RATE_LIMIT_RETRIES = 5
REFUSAL_RE = re.compile(
    r"\b("
    r"could(?: not|n't) find relevant information|"
    r"do(?: not|n't) contain information|"
    r"does not contain information|"
    r"not covered in (?:the )?(?:course )?materials|"
    r"materials do not provide|"
    r"cannot answer (?:that|this) question based on|"
    r"unable to answer (?:that|this) question based on|"
    r"not enough information in (?:the )?(?:course )?materials"
    r")\b",
    re.IGNORECASE,
)


class Pacer:
    def __init__(self) -> None:
        self.last_call_started = 0.0

    async def wait_async(self) -> None:
        delay = SECONDS_BETWEEN_LLM_CALLS - (
            time.monotonic() - self.last_call_started
        )
        if delay > 0:
            await asyncio.sleep(delay)
        self.last_call_started = time.monotonic()

    def wait_sync(self) -> None:
        delay = SECONDS_BETWEEN_LLM_CALLS - (
            time.monotonic() - self.last_call_started
        )
        if delay > 0:
            time.sleep(delay)
        self.last_call_started = time.monotonic()


def _is_explicit_refusal(answer: str) -> bool:
    return bool(REFUSAL_RE.search(answer))


def _normalize_out_of_context_scores(
    result: dict[str, Any],
) -> None:
    if not result.get("is_out_of_context") or result.get("expected_pages"):
        return
    diagnostics = result.get("retrieval_diagnostics") or {}
    valid_abstention = bool(
        diagnostics.get("early_abstention_fired")
        or _is_explicit_refusal(result.get("answer", ""))
    )
    result["out_of_context_scoring"] = {
        "valid_abstention": valid_abstention,
        "precision_recall_policy": (
            "1.0 for a valid abstention; 0.0 when the answer fails to abstain"
        ),
    }
    result["scores"]["context_precision"] = 1.0 if valid_abstention else 0.0
    result["scores"]["context_recall"] = 1.0 if valid_abstention else 0.0


def _metric_gap_breakdown(
    items: list[dict[str, Any]],
    metrics: list[str],
) -> list[dict[str, Any]]:
    gaps = []
    for item in items:
        for metric in metrics:
            score = item["scores"][metric]
            if score >= 1.0:
                continue
            diagnostics = item.get("retrieval_diagnostics") or {}
            selected_pages = {
                chunk["page"]
                for chunk in item.get("retrieved_chunks", [])
            }
            missing_pages = sorted(
                set(item.get("expected_pages", [])) - selected_pages
            )
            if item.get("is_out_of_context") and not item.get(
                "out_of_context_scoring", {}
            ).get("valid_abstention", False):
                cause = "The generated answer did not clearly abstain on a no-evidence trap."
            elif missing_pages:
                cause = (
                    f"Page-aware retrieval omitted expected page(s) {missing_pages}; "
                    "review candidate-pool coverage, query rewrite, and distance cut."
                )
            elif metric == "context_precision":
                cause = (
                    "The judge marked selected context irrelevant; inspect selected-page "
                    "relevance and same-page chunk content."
                )
            elif metric in ("faithfulness", "answer_accuracy"):
                cause = (
                    "Retrieved expected pages were present, but answer generation or "
                    "judge scoring found unsupported/incomplete content."
                )
            else:
                cause = "Judge scoring remained below full credit despite retrieved expected pages."
            gaps.append({
                "id": item["id"],
                "suite": item.get("suite"),
                "category": item["category"],
                "metric": metric,
                "score": score,
                "retrieved_l2_distances": [
                    entry.get("squared_l2_distance")
                    for entry in diagnostics.get("dense_results", [])
                ],
                "selected_chunks": diagnostics.get("rrf_results", []),
                "early_abstention_fired": diagnostics.get(
                    "early_abstention_fired"
                ),
                "judge_reasoning": item["scores"].get("reasoning"),
                "root_cause": cause,
            })
    return gaps


def _validate_datasets(
    single_cases: list[dict[str, Any]],
    chain_cases: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    if len(single_cases) != 25 or len(chain_cases) != 14:
        raise ValueError("Expected 25 single-turn and 14 multi-turn cases")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in chain_cases:
        groups[case["chain_id"]].append(case)
    for chain_id, cases in groups.items():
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
    return dict(groups)


def _save_results(
    single_results: list[dict[str, Any]],
    chain_results: list[dict[str, Any]],
    complete: bool,
    hashes: dict[str, str],
) -> dict[str, Any]:
    all_results = single_results + chain_results
    summary = memory_eval._summary(all_results)
    comparison = {
        name: json.loads(path.read_text(encoding="utf-8"))["summary"]
        for name, path in (
            ("post_hardening", POST_PATH),
            ("hybrid_calibrated", HYBRID_PATH),
            ("page_aware_hybrid", PAGE_AWARE_PATH),
        )
    }
    payload = {
        "complete": complete,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "answer_model": memory_eval.ANSWER_MODEL,
        "judge_models": list(memory_eval.JUDGE_MODELS),
        "metrics": list(memory_eval.METRICS),
        "retrieval": {
            "method": "dense_weighted_rrf_bm25_tight_margin_page_aware",
            "dense_k": 20,
            "rrf_weights": {
                "dense": rag.RRF_DENSE_WEIGHT,
                "bm25": rag.RRF_BM25_WEIGHT,
                "constant": rag.RRF_CONSTANT,
            },
            "rag_min_chunks": rag.RAG_MIN_CHUNKS,
            "rag_max_chunks": rag.RAG_MAX_CHUNKS,
            "rag_max_distance": rag.RAG_MAX_DISTANCE,
            "rag_max_relative_l2_margin": rag.RAG_MAX_RELATIVE_L2_MARGIN,
            "multi_hop_distance_margin": rag.MULTI_HOP_DISTANCE_MARGIN,
            "same_page_distance_margin": rag.SAME_PAGE_DISTANCE_MARGIN,
            "seconds_between_llm_calls": SECONDS_BETWEEN_LLM_CALLS,
        },
        "datasets": hashes,
        "summary": summary,
        "comparison_summaries": comparison,
        "single_turn_results": single_results,
        "multi_turn_results": chain_results,
        "results": all_results,
        "metric_gap_breakdown": _metric_gap_breakdown(
            all_results,
            memory_eval.METRICS,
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
    hashes: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not OUTPUT_PATH.exists():
        return [], []
    data = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    if data.get("datasets") != hashes:
        raise ValueError("Existing page-aware checkpoint does not match input hashes")
    single_results = data.get("single_turn_results", [])
    chain_results = data.get("multi_turn_results", [])
    if len({item["id"] for item in single_results}) != len(single_results):
        raise ValueError("Page-aware checkpoint contains duplicate single-turn IDs")
    if len({item["id"] for item in chain_results}) != len(chain_results):
        raise ValueError("Page-aware checkpoint contains duplicate multi-turn IDs")
    print(
        f"Resuming from {len(single_results)} single-turn and "
        f"{len(chain_results)} multi-turn results"
    )
    return single_results, chain_results


async def run() -> None:
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is required for the live evaluation")
    for path in FROZEN_INPUTS:
        if not path.is_file():
            raise FileNotFoundError(f"Required frozen evaluation input missing: {path}")
    frozen_hashes_before = {
        path.name: memory_eval._sha256(path.read_bytes())
        for path in FROZEN_INPUTS
    }
    if frozen_hashes_before[BASELINE_PATH.name] != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Frozen baseline hash mismatch; evaluation refused")

    single_bytes = SINGLE_PATH.read_bytes()
    chain_bytes = CHAIN_PATH.read_bytes()
    pdf_bytes = PDF_PATH.read_bytes()
    single_cases = json.loads(single_bytes)
    chain_cases = json.loads(chain_bytes)
    chain_groups = _validate_datasets(single_cases, chain_cases)
    hashes = {
        "single_turn_sha256": memory_eval._sha256(single_bytes),
        "multi_turn_chain_sha256": memory_eval._sha256(chain_bytes),
        "sample_pdf_sha256": memory_eval._sha256(pdf_bytes),
        "baseline_results_sha256": frozen_hashes_before[BASELINE_PATH.name],
        "post_hardening_results_sha256": frozen_hashes_before[POST_PATH.name],
        "threshold_sweep_results_sha256": frozen_hashes_before[SWEEP_PATH.name],
        "hybrid_calibrated_results_sha256": frozen_hashes_before[HYBRID_PATH.name],
        "page_aware_hybrid_results_sha256": frozen_hashes_before[PAGE_AWARE_PATH.name],
    }
    single_results, chain_results = _load_checkpoint(hashes)

    run_id = uuid.uuid4().hex[:12]
    vector_room_id = f"page_aware_{run_id}"
    original_vector_room_id = memory_eval.VECTOR_ROOM_ID
    memory_eval.VECTOR_ROOM_ID = vector_room_id
    database: memory_eval.EvaluationDatabase | None = None
    temporary_room_ids: list[str] = []
    pacer = Pacer()
    pending_retrievals: dict[str, deque[tuple[list[Any], dict[str, Any]]]] = defaultdict(deque)
    latest_diagnostics: dict[str, Any] | None = None

    original_reformulate = memory_eval._reformulate
    original_stream = memory_eval._stream_with_retry
    original_judge = memory_eval._judge_score
    original_score_case = memory_eval._score_case
    original_retrieve = memory_eval._retrieve

    def retrieve(query: str) -> list[dict[str, Any]]:
        nonlocal latest_diagnostics
        documents, info = rag._hybrid_retrieve(vector_room_id, query, dense_k=20)
        diagnostics = info["retrieval_diagnostics"]
        latest_diagnostics = diagnostics
        pending_retrievals[query].append((documents, info))
        fused_chunks = diagnostics["rrf_results"]
        return [
            {
                "rank": rank,
                "page": int(document.metadata.get("page", 1)),
                "text": document.page_content,
                "squared_l2_distance": fused_chunks[rank - 1][
                    "squared_l2_distance"
                ],
            }
            for rank, document in enumerate(documents, start=1)
        ]

    async def paced_reformulate(
        question: str,
        history: list[dict[str, str]],
    ) -> str:
        if history:
            await pacer.wait_async()
        return await original_reformulate(question, history)

    async def paced_stream(
        room_id: str,
        question: str,
        retrieval_query: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        nonlocal latest_diagnostics
        if not pending_retrievals[retrieval_query]:
            raise RuntimeError(
                f"No prepared retrieval result for query: {retrieval_query}"
            )
        retrieval_result = pending_retrievals[retrieval_query].popleft()
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            await pacer.wait_async()
            answer_parts: list[str] = []
            sources: list[dict[str, Any]] = []
            try:
                async for event in rag.stream_answer(
                    room_id,
                    question,
                    retrieval_room_id=vector_room_id,
                    retrieval_query=retrieval_query,
                    retrieval_result=retrieval_result,
                ):
                    if event.get("type") == "token" and isinstance(event.get("text"), str):
                        answer_parts.append(event["text"])
                    elif event.get("type") == "sources" and isinstance(event.get("sources"), list):
                        sources.extend(event["sources"])
                    elif event.get("type") == "retrieval" and isinstance(event.get("retrieval"), dict):
                        latest_diagnostics = event["retrieval"]
                return "".join(answer_parts), sources
            except Exception as error:
                if (
                    not memory_eval._is_rate_limit_error(error)
                    or attempt == MAX_RATE_LIMIT_RETRIES
                ):
                    raise
                delay = memory_eval._rate_limit_delay_seconds(error, attempt)
                print(f"Groq answer rate limit; waiting {delay:.0f}s before retry")
                await asyncio.sleep(delay)
        raise RuntimeError("Answer retry loop ended unexpectedly")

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
        nonlocal latest_diagnostics
        latest_diagnostics = None
        result = await original_score_case(case, room_id, history, judges, suite)
        if latest_diagnostics is None:
            raise RuntimeError(f"Missing retrieval diagnostics for {case['id']}")
        result["retrieval_diagnostics"] = latest_diagnostics
        _normalize_out_of_context_scores(result)
        return result

    memory_eval._retrieve = retrieve
    memory_eval._reformulate = paced_reformulate
    memory_eval._stream_with_retry = paced_stream
    memory_eval._judge_score = paced_judge
    memory_eval._score_case = score_case

    collection_may_exist = False
    try:
        judges = memory_eval._judge_clients()
        database = memory_eval.EvaluationDatabase()
        upload = UploadFile(filename=PDF_PATH.name, file=io.BytesIO(pdf_bytes))
        collection_may_exist = True
        try:
            filename, chunk_count = await rag.ingest(
                vector_room_id,
                f"page_aware_{run_id}",
                upload,
            )
        finally:
            await upload.close()
        print(f"Ingested {filename}: {chunk_count} chunks into temporary collection")

        single_by_id = {item["id"]: item for item in single_results}
        for index, case in enumerate(single_cases, start=1):
            if case["id"] in single_by_id:
                continue
            room_id = f"page_single_{run_id}_{case['id']}"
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
            _save_results(single_results, chain_results, False, hashes)
            print(f"[single {index:02d}/{len(single_cases):02d}] {case['id']} scored")

        chain_by_id = {item["id"]: item for item in chain_results}
        for chain_id, cases in chain_groups.items():
            cases.sort(key=lambda item: item["turn_index"])
            room_id = f"page_chain_{run_id}_{chain_id}"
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
                        f"Expected {len(case['prior_turns'])} prior turns for {case['id']}; "
                        f"found {len(history)}"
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
                result["cache_miss_hydration"] = case["turn_index"] > 1
                chain_results.append(result)
                chain_by_id[case["id"]] = result
                _save_results(single_results, chain_results, False, hashes)
                print(
                    f"[chain {chain_id} turn {index}/{len(cases)}] "
                    f"{case['id']} scored"
                )

        if len(single_results) != 25 or len(chain_results) != 14:
            raise RuntimeError(
                f"Incomplete live evaluation: {len(single_results)} single-turn, "
                f"{len(chain_results)} multi-turn"
            )
        payload = _save_results(single_results, chain_results, True, hashes)
        print(f"\n{OUTPUT_PATH.stem.replace('_', ' ').title()} live evaluation")
        print(json.dumps(payload["summary"], indent=2))
        print(f"\nSaved full results to {OUTPUT_PATH}")
    finally:
        for room_id in temporary_room_ids:
            evict_room(room_id)
        try:
            if database is not None:
                database.close()
        finally:
            try:
                if collection_may_exist:
                    rag.delete_room(vector_room_id)
            finally:
                memory_eval.VECTOR_ROOM_ID = original_vector_room_id
                memory_eval._retrieve = original_retrieve
                memory_eval._reformulate = original_reformulate
                memory_eval._stream_with_retry = original_stream
                memory_eval._judge_score = original_judge
                memory_eval._score_case = original_score_case
                print("Removed temporary page-aware rooms and Chroma collection")
                temporary_path = OUTPUT_PATH.with_suffix(".tmp")
                if temporary_path.exists():
                    temporary_path.unlink()

    frozen_hashes_after = {
        path.name: memory_eval._sha256(path.read_bytes())
        for path in FROZEN_INPUTS
    }
    if frozen_hashes_after != frozen_hashes_before:
        raise RuntimeError("One or more frozen evaluation artifacts changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH.name,
        help="New results filename within evals/",
    )
    arguments = parser.parse_args()
    output_path = arguments.output
    if not output_path.is_absolute():
        output_path = EVALS_DIR / output_path
    if output_path.resolve().parent != EVALS_DIR.resolve():
        raise ValueError("Evaluation output must be a file directly inside evals/")
    frozen_paths = {path.resolve() for path in FROZEN_INPUTS}
    if output_path.resolve() in frozen_paths:
        raise ValueError(f"Evaluation output must not overwrite a frozen artifact: {output_path}")
    OUTPUT_PATH = output_path
    asyncio.run(run())
