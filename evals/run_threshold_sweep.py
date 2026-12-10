import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EVALS_DIR = Path(__file__).resolve().parent
POST_PATH = EVALS_DIR / "post_hardening_results.json"
OUTPUT_PATH = EVALS_DIR / "threshold_sweep_results.json"
BASELINE_PATH = EVALS_DIR / "baseline_results.json"
EXPECTED_BASELINE_SHA256 = (
    "965b9e7f0e7aba9a3ffb3cc348a2ad7aa9c50f6078d928b9bdfe851af096a824"
)
METRICS = (
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_accuracy",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "p25": None, "median": None, "p75": None, "max": None}
    ordered = sorted(values)

    def percentile(q: float) -> float:
        position = (len(ordered) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return round(ordered[lower] * (1 - fraction) + ordered[upper] * fraction, 4)

    return {
        "min": round(ordered[0], 4),
        "p25": percentile(0.25),
        "median": percentile(0.50),
        "p75": percentile(0.75),
        "max": round(ordered[-1], 4),
    }


def _distance_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    rank1 = [
        item["retrieval_diagnostics"]["squared_l2_distances"][0]["squared_l2_distance"]
        for item in items
        if item.get("retrieval_diagnostics", {}).get("squared_l2_distances")
    ]
    ranks2to5 = []
    for item in items:
        ranks = item.get("retrieval_diagnostics", {}).get("squared_l2_distances", [])
        ranks2to5.extend(
            entry["squared_l2_distance"]
            for entry in ranks
            if entry["rank"] >= 2
        )
    all_distances = [
        entry["squared_l2_distance"]
        for item in items
        for entry in item.get("retrieval_diagnostics", {}).get(
            "squared_l2_distances", []
        )
    ]
    return {
        "count": len(items),
        "all_chunk_distances": _quantiles(all_distances),
        "rank1_distances": _quantiles(rank1),
        "ranks2_to5_distances": _quantiles(ranks2to5),
    }


def _average(items: list[dict[str, Any]], metric: str) -> float:
    if not items:
        return 0.0
    return round(sum(item["proxy_scores"][metric] for item in items) / len(items), 4)


def _summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    categories = (
        "factual",
        "multi_hop",
        "out_of_context",
        "multi_turn_chain",
    )
    per_category = {}
    for category in categories:
        category_items = [
            item for item in items if item["category"] == category
        ]
        per_category[category] = {
            "count": len(category_items),
            **{
                metric: _average(category_items, metric)
                for metric in METRICS
            },
        }
    per_category["single_turn"] = {
        "count": sum(
            item["category"] in ("factual", "multi_hop", "out_of_context")
            for item in items
        ),
        **{
            metric: _average(
                [
                    item
                    for item in items
                    if item["suite"] == "single_turn"
                ],
                metric,
            )
            for metric in METRICS
        },
    }
    per_category["multi_turn_in_context"] = {
        "count": sum(
            item["category"] == "multi_turn_chain"
            and not item["is_out_of_context"]
            for item in items
        ),
        **{
            metric: _average(
                [
                    item
                    for item in items
                    if item["category"] == "multi_turn_chain"
                    and not item["is_out_of_context"]
                ],
                metric,
            )
            for metric in METRICS
        },
    }
    per_category["multi_turn_out_of_context"] = {
        "count": sum(
            item["category"] == "multi_turn_chain"
            and item["is_out_of_context"]
            for item in items
        ),
        **{
            metric: _average(
                [
                    item
                    for item in items
                    if item["category"] == "multi_turn_chain"
                    and item["is_out_of_context"]
                ],
                metric,
            )
            for metric in METRICS
        },
    }
    return {
        "count": len(items),
        **{
            metric: _average(items, metric)
            for metric in METRICS
        },
        "per_category": per_category,
    }


def _select_chunks(
    item: dict[str, Any],
    threshold: float,
    max_chunks: int | None,
    relative_margin: float | None,
) -> tuple[list[dict[str, Any]], bool]:
    chunks = item["retrieved_chunks"]
    if not chunks:
        return [], item["is_out_of_context"]

    distance_by_rank = {
        entry["rank"]: entry["squared_l2_distance"]
        for entry in item.get("retrieval_diagnostics", {}).get(
            "squared_l2_distances", []
        )
    }
    if not distance_by_rank:
        distance_by_rank = {
            chunk["rank"]: chunk.get("squared_l2_distance")
            for chunk in chunks
        }

    finite = [
        chunk
        for chunk in chunks
        if isinstance(distance_by_rank.get(chunk["rank"]), (int, float))
        and float(distance_by_rank[chunk["rank"]]) <= threshold
    ]
    if not finite:
        return [], True

    best_distance = min(
        float(distance_by_rank[chunk["rank"]])
        for chunk in finite
    )
    if relative_margin is not None:
        finite = [
            chunk
            for chunk in finite
            if float(distance_by_rank[chunk["rank"]])
            <= best_distance + relative_margin
        ]
    if max_chunks is not None:
        finite = finite[:max_chunks]
    return finite, not finite and item["is_out_of_context"]


def _proxy_scores(
    item: dict[str, Any],
    selected_chunks: list[dict[str, Any]],
    early_abstention: bool,
) -> dict[str, float]:
    if early_abstention:
        if item["is_out_of_context"]:
            return {
                "context_precision": 1.0,
                "context_recall": 1.0,
                "faithfulness": 1.0,
                "answer_accuracy": 1.0,
            }
        return {
            "context_precision": 0.0,
            "context_recall": 0.0,
            "faithfulness": 1.0,
            "answer_accuracy": 0.0,
        }

    if item["is_out_of_context"]:
        return {
            "context_precision": 0.0,
            "context_recall": 1.0,
            "faithfulness": 1.0,
            "answer_accuracy": 1.0,
        }

    expected_pages = set(item.get("expected_pages", []))
    selected_pages = {
        int(chunk["page"])
        for chunk in selected_chunks
    }
    relevant_count = sum(
        int(chunk["page"]) in expected_pages
        for chunk in selected_chunks
    )
    precision = (
        relevant_count / len(selected_chunks)
        if selected_chunks
        else 0.0
    )
    recall = (
        len(expected_pages & selected_pages) / len(expected_pages)
        if expected_pages
        else 1.0
    )
    original = item["scores"]
    faithfulness = round(
        original["faithfulness"] * recall,
        4,
    )
    answer_accuracy = round(
        original["answer_accuracy"] * recall,
        4,
    )
    return {
        "context_precision": round(precision, 4),
        "context_recall": round(recall, 4),
        "faithfulness": faithfulness,
        "answer_accuracy": answer_accuracy,
    }


def _sweep() -> dict[str, Any]:
    baseline_hash = _sha256(BASELINE_PATH)
    if baseline_hash != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Baseline hash mismatch; sweep refused to run")

    post_hash_before = _sha256(POST_PATH)
    data = json.loads(POST_PATH.read_text(encoding="utf-8"))
    items = data["single_turn_results"] + data["multi_turn_results"]
    if len(items) != 39:
        raise ValueError(f"Expected 39 post-hardening cases, found {len(items)}")

    single_in_context = [
        item
        for item in data["single_turn_results"]
        if not item["is_out_of_context"]
    ]
    single_factual = [
        item for item in single_in_context if item["category"] == "factual"
    ]
    single_multi_hop = [
        item for item in single_in_context if item["category"] == "multi_hop"
    ]
    single_traps = [
        item
        for item in data["single_turn_results"]
        if item["is_out_of_context"]
    ]
    multi_in_context = [
        item
        for item in data["multi_turn_results"]
        if not item["is_out_of_context"]
    ]
    multi_traps = [
        item
        for item in data["multi_turn_results"]
        if item["is_out_of_context"]
    ]
    trap_items = single_traps + multi_traps

    candidate_thresholds = (0.60, 0.65, 0.70, 0.72, 0.75, 0.80, 1.0)
    candidate_rules = (
        {"name": "threshold_only", "max_chunks": None, "relative_margin": None},
        {"name": "threshold_plus_max3", "max_chunks": 3, "relative_margin": None},
        {"name": "threshold_plus_margin015", "max_chunks": None, "relative_margin": 0.15},
        {
            "name": "threshold_plus_max3_margin015",
            "max_chunks": 3,
            "relative_margin": 0.15,
        },
    )

    configurations = []
    for threshold in candidate_thresholds:
        for rule in candidate_rules:
            replay_items = []
            for item in items:
                selected, early_abstention = _select_chunks(
                    item,
                    threshold,
                    rule["max_chunks"],
                    rule["relative_margin"],
                )
                proxy_scores = _proxy_scores(
                    item,
                    selected,
                    early_abstention,
                )
                replay_items.append({
                    "id": item["id"],
                    "suite": item["suite"],
                    "category": item["category"],
                    "is_out_of_context": item["is_out_of_context"],
                    "expected_pages": item["expected_pages"],
                    "selected_chunk_count": len(selected),
                    "selected_pages": sorted(
                        {int(chunk["page"]) for chunk in selected}
                    ),
                    "selected_distances": [
                        {
                            "rank": chunk["rank"],
                            "page": chunk["page"],
                            "squared_l2_distance": chunk[
                                "squared_l2_distance"
                            ],
                        }
                        for chunk in selected
                    ],
                    "early_abstention_fired": early_abstention,
                    "original_scores": item["scores"],
                    "proxy_scores": proxy_scores,
                    "live_regeneration_required": (
                        early_abstention
                        or len(selected)
                        != len(item["retrieved_chunks"])
                    ),
                })

            out_of_context_items = [
                item
                for item in replay_items
                if item["is_out_of_context"]
            ]
            configurations.append({
                "rag_max_distance": threshold,
                "chunk_rule": rule["name"],
                "max_chunks": rule["max_chunks"],
                "relative_margin": rule["relative_margin"],
                "metric_mode": (
                    "offline_page-and-distance-proxy; original stored "
                    "faithfulness/accuracy reused"
                ),
                "summary": _summary(replay_items),
                "early_abstention_count_out_of_context": sum(
                    item["early_abstention_fired"]
                    for item in out_of_context_items
                ),
                "live_regeneration_required_count": sum(
                    item["live_regeneration_required"]
                    for item in replay_items
                ),
                "items": replay_items,
            })

    payload = {
        "complete": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": {
            "post_hardening_results": str(POST_PATH.resolve()),
            "post_hardening_sha256": post_hash_before,
            "baseline_results_sha256": baseline_hash,
        },
        "methodology": {
            "llm_calls_made": 0,
            "retrieval_source": (
                "Stored retrieved_chunks and squared_l2_distance values from "
                "post_hardening_results.json"
            ),
            "context_precision_proxy": (
                "Selected chunks on an expected-page match divided by selected "
                "chunk count."
            ),
            "context_recall_proxy": (
                "Expected pages represented in selected chunks divided by expected "
                "page count."
            ),
            "out_of_context_recall_proxy": (
                "Early abstention: 1.0; chunks retained: 1.0 because no evidence "
                "pages are required."
            ),
            "faithfulness_accuracy_proxy": (
                "For in-context items, stored faithfulness/accuracy are multiplied "
                "by page-recall coverage. For early in-context abstention, "
                "faithfulness=1.0 and accuracy=0.0. Out-of-context answers reuse "
                "1.0 abstention scores."
            ),
            "important": (
                "These are offline page/distance proxies, not live judge results. "
                "Candidate configs with live_regeneration_required should be graded "
                "again before deployment."
            ),
        },
        "distance_distributions": {
            "single_turn_in_context": _distance_summary(single_in_context),
            "single_turn_factual": _distance_summary(single_factual),
            "single_turn_multi_hop": _distance_summary(single_multi_hop),
            "single_turn_out_of_context": _distance_summary(single_traps),
            "multi_turn_in_context": _distance_summary(multi_in_context),
            "multi_turn_out_of_context": _distance_summary(multi_traps),
            "trap_items_O01_O05_C06": _distance_summary(trap_items),
        },
        "configurations": configurations,
        "baseline_results_read_only_summary": data["summary"],
    }

    post_hash_after = _sha256(POST_PATH)
    if post_hash_after != post_hash_before:
        raise RuntimeError("Post-hardening input changed during sweep")
    if _sha256(BASELINE_PATH) != EXPECTED_BASELINE_SHA256:
        raise RuntimeError("Baseline changed during sweep")
    return payload


def main() -> None:
    payload = _sweep()
    temporary_path = OUTPUT_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(OUTPUT_PATH)
    print(
        f"Saved {len(payload['configurations'])} offline configurations "
        f"to {OUTPUT_PATH}"
    )
    for configuration in payload["configurations"]:
        summary = configuration["summary"]
        print(
            f"{configuration['rag_max_distance']:0.2f} "
            f"{configuration['chunk_rule']:<29} "
            f"P={summary['context_precision']:.4f} "
            f"R={summary['context_recall']:.4f} "
            f"F={summary['faithfulness']:.4f} "
            f"A={summary['answer_accuracy']:.4f} "
            f"abst={configuration['early_abstention_count_out_of_context']}"
        )


if __name__ == "__main__":
    main()
