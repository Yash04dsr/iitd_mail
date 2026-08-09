#!/usr/bin/env python3
"""
Parameter sweep to find optimal top_k and rerank_candidates.

Disables query expansion during sweep for speed (adds ~3s/query via LLM).
Tests query expansion as a separate toggle at the end with the best config.
"""

from __future__ import annotations

import json
import time
import copy
from pathlib import Path
from itertools import product

BASE_DIR = Path(__file__).parent
EVAL_PATH = BASE_DIR / "eval" / "retrieval_test.json"
RESULTS_PATH = BASE_DIR / "eval" / "sweep_results.json"

TOP_K_VALUES = [4, 6, 8, 10]
RERANK_CANDIDATES_VALUES = [10, 15, 20, 25]


def load_test_set() -> list[dict]:
    with open(EVAL_PATH, "r") as f:
        return json.load(f)


def evaluate_config(
    top_k: int,
    rerank_candidates: int,
    config: dict,
    test_set: list[dict],
    use_reranker: bool = True,
    use_query_expansion: bool = False,
) -> dict:
    from knowledge_base import retrieve

    cfg = copy.deepcopy(config)
    cfg.setdefault("retrieval", {})["rerank_candidates"] = rerank_candidates

    recall_hits = 0
    mrr_sum = 0.0
    keyword_hits = 0
    total = len(test_set)

    start = time.time()

    for test_case in test_set:
        query = test_case["query"]
        expected_sources = [s.lower() for s in test_case["expected_sources"]]
        expected_keywords = [kw.lower() for kw in test_case.get("expected_keywords_in_chunk", [])]

        try:
            results = retrieve(
                query,
                top_k=top_k,
                config=cfg,
                use_reranker=use_reranker,
                use_query_expansion=use_query_expansion,
            )
        except Exception as e:
            print(f"    ERROR: {e}")
            continue

        retrieved_sources = [r["source"].lower() for r in results]

        source_hit = any(
            any(exp in src for exp in expected_sources)
            for src in retrieved_sources
        )
        if source_hit:
            recall_hits += 1

        first_correct_rank = None
        for rank, src in enumerate(retrieved_sources, 1):
            if any(exp in src for exp in expected_sources):
                first_correct_rank = rank
                break
        if first_correct_rank:
            mrr_sum += 1.0 / first_correct_rank

        all_text = " ".join(r["text"].lower() for r in results)
        if expected_keywords and all(kw in all_text for kw in expected_keywords):
            keyword_hits += 1
        elif not expected_keywords:
            keyword_hits += 1

    elapsed = time.time() - start

    return {
        "top_k": top_k,
        "rerank_candidates": rerank_candidates,
        "use_reranker": use_reranker,
        "use_query_expansion": use_query_expansion,
        "recall": round(recall_hits / total, 3) if total else 0,
        "mrr": round(mrr_sum / total, 3) if total else 0,
        "keyword_hit_rate": round(keyword_hits / total, 3) if total else 0,
        "recall_hits": recall_hits,
        "total": total,
        "elapsed_s": round(elapsed, 1),
    }


def main():
    import yaml
    with open(BASE_DIR / "config.yaml") as f:
        config = yaml.safe_load(f)

    test_set = load_test_set()

    combos = [(k, r) for k, r in product(TOP_K_VALUES, RERANK_CANDIDATES_VALUES) if r >= k]
    print(f"Parameter Sweep: {len(combos)} configs | {len(test_set)} queries each")
    print(f"  top_k values: {TOP_K_VALUES}")
    print(f"  rerank_candidates values: {RERANK_CANDIDATES_VALUES}")
    print(f"  (Query expansion OFF for speed during sweep)")
    print("=" * 80)

    all_results = []

    for i, (top_k, rerank_cands) in enumerate(combos, 1):
        print(f"  [{i:2d}/{len(combos)}] top_k={top_k:2d}, rerank={rerank_cands:2d} ...", end=" ", flush=True)
        result = evaluate_config(top_k, rerank_cands, config, test_set)
        all_results.append(result)
        print(f"Recall={result['recall']:.3f} MRR={result['mrr']:.3f} KW={result['keyword_hit_rate']:.3f} ({result['elapsed_s']}s)")

    # Baselines
    print("\n--- Baselines ---")
    print(f"  [BL] No reranker, top_k=6 ...", end=" ", flush=True)
    bl_no_reranker = evaluate_config(6, 12, config, test_set, use_reranker=False)
    print(f"Recall={bl_no_reranker['recall']:.3f} MRR={bl_no_reranker['mrr']:.3f}")

    # Find best config and test WITH query expansion
    ranked = sorted(all_results, key=lambda x: (x["recall"], x["mrr"]), reverse=True)
    best = ranked[0]

    print(f"\n--- Testing best config WITH query expansion (slower) ---")
    print(f"  top_k={best['top_k']}, rerank={best['rerank_candidates']} + expansion ...", end=" ", flush=True)
    best_with_expansion = evaluate_config(
        best["top_k"], best["rerank_candidates"], config, test_set, use_query_expansion=True
    )
    print(f"Recall={best_with_expansion['recall']:.3f} MRR={best_with_expansion['mrr']:.3f} ({best_with_expansion['elapsed_s']}s)")

    # Summary
    print("\n" + "=" * 80)
    print("RESULTS RANKED BY (Recall, MRR):")
    print("=" * 80)
    print(f"{'#':<4} {'top_k':<7} {'rerank':<8} {'Recall':<9} {'MRR':<9} {'KW_Hit':<9} {'Time(s)':<8}")
    print("-" * 60)
    for i, r in enumerate(ranked[:8], 1):
        marker = " <-- BEST" if i == 1 else ""
        print(f"  {i:<2} {r['top_k']:<7} {r['rerank_candidates']:<8} {r['recall']:<9.3f} {r['mrr']:<9.3f} {r['keyword_hit_rate']:<9.3f} {r['elapsed_s']:<8.1f}{marker}")

    print(f"\n  Baseline (no reranker, k=6):   Recall={bl_no_reranker['recall']:.3f} MRR={bl_no_reranker['mrr']:.3f}")
    print(f"  Best + query expansion:        Recall={best_with_expansion['recall']:.3f} MRR={best_with_expansion['mrr']:.3f}")

    expansion_helps = best_with_expansion["recall"] > best["recall"] or best_with_expansion["mrr"] > best["mrr"]

    print(f"\n{'='*80}")
    print("RECOMMENDED CONFIG:")
    print(f"  top_k = {best['top_k']}")
    print(f"  rerank_candidates = {best['rerank_candidates']}")
    print(f"  use_query_expansion = {expansion_helps}")
    print(f"  Expected Recall@{best['top_k']} = {max(best['recall'], best_with_expansion['recall']):.3f}")
    print(f"  Expected MRR = {max(best['mrr'], best_with_expansion['mrr']):.3f}")
    print(f"{'='*80}")

    # Save
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    output = {
        "ranked": ranked,
        "baseline_no_reranker": bl_no_reranker,
        "best_with_expansion": best_with_expansion,
        "recommended": {
            "top_k": best["top_k"],
            "rerank_candidates": best["rerank_candidates"],
            "use_query_expansion": expansion_helps,
        },
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nFull results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
