#!/usr/bin/env python3
"""
Evaluation script for the RAG retrieval pipeline.

Measures:
- Recall@K: fraction of queries where at least one correct source is in top-K
- MRR (Mean Reciprocal Rank): average of 1/rank of first correct result
- Keyword hit rate: fraction of queries where expected keywords appear in retrieved chunks

Usage:
    python eval_retrieval.py
    python eval_retrieval.py --top-k 6
    python eval_retrieval.py --no-reranker    # test without reranker
    python eval_retrieval.py --eval-embeddings # compare embedding models
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).parent
EVAL_PATH = BASE_DIR / "eval" / "retrieval_test.json"


def load_test_set() -> list[dict]:
    with open(EVAL_PATH, "r") as f:
        return json.load(f)


def evaluate(
    top_k: int = 6,
    use_reranker: bool = True,
    use_query_expansion: bool = True,
    verbose: bool = False,
) -> dict:
    """Run evaluation and return metrics."""
    from knowledge_base import retrieve, _load_config

    config = _load_config()
    test_set = load_test_set()

    recall_hits = 0
    mrr_sum = 0.0
    keyword_hits = 0
    total = len(test_set)
    failures = []

    print(f"Evaluating {total} queries (top_k={top_k}, reranker={use_reranker}, expansion={use_query_expansion})")
    print("=" * 60)

    start_time = time.time()

    for i, test_case in enumerate(test_set):
        query = test_case["query"]
        expected_sources = [s.lower() for s in test_case["expected_sources"]]
        expected_keywords = [kw.lower() for kw in test_case.get("expected_keywords_in_chunk", [])]

        try:
            results = retrieve(
                query,
                top_k=top_k,
                config=config,
                use_reranker=use_reranker,
                use_query_expansion=use_query_expansion,
            )
        except Exception as e:
            print(f"  [{i+1}] FAIL: {query[:50]} — {e}")
            failures.append({"query": query, "error": str(e)})
            continue

        # Recall@K: is any expected source in the results?
        retrieved_sources = [r["source"].lower() for r in results]
        source_hit = any(
            any(exp in src for exp in expected_sources)
            for src in retrieved_sources
        )
        if source_hit:
            recall_hits += 1

        # MRR: rank of first correct result
        first_correct_rank = None
        for rank, src in enumerate(retrieved_sources, 1):
            if any(exp in src for exp in expected_sources):
                first_correct_rank = rank
                break
        if first_correct_rank:
            mrr_sum += 1.0 / first_correct_rank

        # Keyword hit: do expected keywords appear in any retrieved chunk?
        all_text = " ".join(r["text"].lower() for r in results)
        kw_hit = all(kw in all_text for kw in expected_keywords) if expected_keywords else True
        if kw_hit:
            keyword_hits += 1

        if verbose:
            status = "HIT" if source_hit else "MISS"
            print(f"  [{i+1}] {status} | MRR={1.0/first_correct_rank if first_correct_rank else 0:.2f} | {query[:60]}")
            if not source_hit:
                print(f"       Expected: {expected_sources}")
                print(f"       Got:      {retrieved_sources}")

    elapsed = time.time() - start_time

    metrics = {
        "recall_at_k": recall_hits / total if total > 0 else 0,
        "mrr": mrr_sum / total if total > 0 else 0,
        "keyword_hit_rate": keyword_hits / total if total > 0 else 0,
        "total_queries": total,
        "recall_hits": recall_hits,
        "failures": len(failures),
        "elapsed_seconds": round(elapsed, 1),
        "config": {
            "top_k": top_k,
            "use_reranker": use_reranker,
            "use_query_expansion": use_query_expansion,
        },
    }

    return metrics


def print_metrics(metrics: dict):
    print("\n" + "=" * 60)
    print("RETRIEVAL EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Recall@{metrics['config']['top_k']}:      {metrics['recall_at_k']:.3f} ({metrics['recall_hits']}/{metrics['total_queries']})")
    print(f"  MRR:             {metrics['mrr']:.3f}")
    print(f"  Keyword Hit Rate: {metrics['keyword_hit_rate']:.3f}")
    print(f"  Failures:        {metrics['failures']}")
    print(f"  Time:            {metrics['elapsed_seconds']}s")
    print(f"  Reranker:        {'ON' if metrics['config']['use_reranker'] else 'OFF'}")
    print(f"  Query Expansion: {'ON' if metrics['config']['use_query_expansion'] else 'OFF'}")
    print("=" * 60)

    target_recall = 0.90
    target_mrr = 0.70
    print(f"\n  Targets: Recall@K > {target_recall}, MRR > {target_mrr}")
    recall_ok = metrics["recall_at_k"] >= target_recall
    mrr_ok = metrics["mrr"] >= target_mrr
    print(f"  Recall: {'PASS' if recall_ok else 'FAIL'}")
    print(f"  MRR:    {'PASS' if mrr_ok else 'FAIL'}")


def compare_embeddings():
    """Compare different embedding model sizes on the test set."""
    import knowledge_base as kb

    print("Comparing embedding models...")
    print("NOTE: This requires rebuilding the index for each model.\n")

    models_to_test = [
        ("batiai/qwen3-embedding:0.6b", "0.6B (current)"),
        ("batiai/qwen3-embedding:1.5b", "1.5B (upgrade candidate)"),
    ]

    results = []
    for model_name, label in models_to_test:
        print(f"\n--- Testing: {label} ({model_name}) ---")
        kb.EMBED_MODEL = model_name
        kb._INDEX_CACHE.clear()

        try:
            config = kb._load_config()
            kb.build_index(config, force=True)
            metrics = evaluate(use_reranker=True, use_query_expansion=True, verbose=False)
            metrics["model"] = model_name
            metrics["label"] = label
            results.append(metrics)
            print_metrics(metrics)
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append({"model": model_name, "label": label, "error": str(e)})

    print("\n\n" + "=" * 60)
    print("EMBEDDING MODEL COMPARISON SUMMARY")
    print("=" * 60)
    for r in results:
        if "error" in r:
            print(f"  {r['label']}: FAILED — {r['error']}")
        else:
            print(f"  {r['label']}: Recall={r['recall_at_k']:.3f}, MRR={r['mrr']:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval pipeline")
    parser.add_argument("--top-k", type=int, default=6, help="Number of results to retrieve")
    parser.add_argument("--no-reranker", action="store_true", help="Disable reranker")
    parser.add_argument("--no-expansion", action="store_true", help="Disable query expansion")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show per-query results")
    parser.add_argument("--eval-embeddings", action="store_true", help="Compare embedding models")
    args = parser.parse_args()

    if args.eval_embeddings:
        compare_embeddings()
        return

    metrics = evaluate(
        top_k=args.top_k,
        use_reranker=not args.no_reranker,
        use_query_expansion=not args.no_expansion,
        verbose=args.verbose,
    )
    print_metrics(metrics)

    output_path = BASE_DIR / "eval" / "last_eval_results.json"
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
