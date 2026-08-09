#!/usr/bin/env python3
"""
Parameter sweep for k_initial (rerank_candidates) and k_final (top_k).

Evaluates:
1. Retrieval metrics: MRR, Recall@5
2. Answer quality via LLM-as-judge: Accuracy, Completeness, Clarity,
   Conciseness, Relevance, Style/Instructions-following
3. Latency per query

Outputs a ranked table of configs and saves results to JSON.
"""

from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path

import requests
import yaml

BASE_DIR = Path(__file__).parent
EVAL_PATH = BASE_DIR / "eval" / "retrieval_test.json"
RESULTS_PATH = BASE_DIR / "eval" / "k_sweep_results.json"

K_INITIAL_VALUES = [10, 15, 20, 30]
K_FINAL_VALUES = [3, 5, 7, 10]

JUDGE_PROMPT = """You are evaluating the quality of a RAG system's answer to a query about IIT Delhi Office of Career Services (OCS) policies.

QUERY: {query}

RETRIEVED CONTEXT (what the system found):
{context}

Rate the retrieved context on these criteria (1-5 scale each):

1. ACCURACY: Are the facts correct and from authoritative sources? (5=all facts correct, 1=contains errors)
2. COMPLETENESS: Does it contain enough info to fully answer the query? (5=complete answer possible, 1=missing key info)
3. CLARITY: Is the retrieved text clear and readable? (5=very clear, 1=confusing/garbled)
4. CONCISENESS: Is it focused without too much irrelevant content? (5=tight and relevant, 1=lots of noise)
5. RELEVANCE: How relevant is the context to the specific query? (5=directly answers, 1=unrelated)
6. STYLE_INSTRUCTION: Would this context enable a well-formatted, professional reply? (5=yes, 1=no)

Respond with ONLY a JSON object:
{{"accuracy": <1-5>, "completeness": <1-5>, "clarity": <1-5>, "conciseness": <1-5>, "relevance": <1-5>, "style_instruction": <1-5>}}"""


def load_config() -> dict:
    with open(BASE_DIR / "config.yaml") as f:
        return yaml.safe_load(f)


def load_test_set() -> list[dict]:
    with open(EVAL_PATH) as f:
        return json.load(f)


def call_judge(query: str, context: str, config: dict) -> dict:
    """Use qwen3:8b as LLM judge to score retrieval quality."""
    ollama_cfg = config.get("ollama", {})
    model = ollama_cfg.get("model", "qwen3:8b")
    host = ollama_cfg.get("host", "http://localhost:11434")

    prompt = JUDGE_PROMPT.format(query=query, context=context[:3000])

    try:
        resp = requests.post(
            f"{host}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 256},
            },
            timeout=60,
        )
        resp.raise_for_status()
        raw = resp.json().get("response", "")
        # Strip think tags
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
        if match:
            scores = json.loads(match.group())
            return scores
    except Exception as e:
        print(f"    Judge error: {e}")

    return {}


def evaluate_config(
    k_initial: int,
    k_final: int,
    config: dict,
    test_set: list[dict],
    run_judge: bool = False,
) -> dict:
    """Evaluate a single (k_initial, k_final) configuration."""
    from knowledge_base import retrieve, _INDEX_CACHE

    cfg = copy.deepcopy(config)
    cfg["retrieval"]["rerank_candidates"] = k_initial

    recall5_hits = 0
    mrr_sum = 0.0
    total = len(test_set)
    latencies = []

    judge_scores_sum = {
        "accuracy": 0.0, "completeness": 0.0, "clarity": 0.0,
        "conciseness": 0.0, "relevance": 0.0, "style_instruction": 0.0,
    }
    judge_count = 0

    for tc in test_set:
        query = tc["query"]
        expected_sources = [s.lower() for s in tc["expected_sources"]]

        start = time.time()
        try:
            results = retrieve(
                query,
                top_k=k_final,
                config=cfg,
                use_reranker=True,
                use_query_expansion=False,
            )
        except Exception as e:
            print(f"    ERROR: {e}")
            latencies.append(0)
            continue
        elapsed = time.time() - start
        latencies.append(elapsed)

        # Recall@5: did any of the top-5 results match expected source?
        top5_sources = [r["source"].lower() for r in results[:5]]
        hit = any(any(exp in src for exp in expected_sources) for src in top5_sources)
        if hit:
            recall5_hits += 1

        # MRR: rank of first correct result
        all_sources = [r["source"].lower() for r in results]
        for rank, src in enumerate(all_sources, 1):
            if any(exp in src for exp in expected_sources):
                mrr_sum += 1.0 / rank
                break

        # LLM-as-judge
        if run_judge and results:
            context = "\n\n---\n\n".join(
                f"[Source: {r['source']}]\n{r['text'][:500]}" for r in results[:5]
            )
            scores = call_judge(query, context, config)
            if scores:
                for key in judge_scores_sum:
                    judge_scores_sum[key] += scores.get(key, 0)
                judge_count += 1

    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    result = {
        "k_initial": k_initial,
        "k_final": k_final,
        "recall_at_5": round(recall5_hits / total, 3) if total else 0,
        "mrr": round(mrr_sum / total, 3) if total else 0,
        "avg_latency_s": round(avg_latency, 2),
        "total_queries": total,
    }

    if judge_count > 0:
        for key in judge_scores_sum:
            result[f"judge_{key}"] = round(judge_scores_sum[key] / judge_count, 2)
        result["judge_avg"] = round(
            sum(judge_scores_sum.values()) / (judge_count * 6), 2
        )
        result["judge_count"] = judge_count

    return result


def main():
    config = load_config()
    test_set = load_test_set()

    # Use 8 representative queries for speed (covers different doc types)
    subset_indices = [0, 2, 3, 4, 7, 13, 17, 24]
    test_subset = [test_set[i] for i in subset_indices if i < len(test_set)]

    combos = [(ki, kf) for ki in K_INITIAL_VALUES for kf in K_FINAL_VALUES if ki >= kf]
    print(f"K-Sweep: {len(combos)} configs x {len(test_subset)} queries")
    print(f"  k_initial (rerank_candidates): {K_INITIAL_VALUES}")
    print(f"  k_final (top_k): {K_FINAL_VALUES}")
    print(f"  Query expansion: OFF (for fair comparison)")
    print(f"  LLM-as-Judge: ON (quality scoring)")
    print("=" * 90)
    print(f"{'k_init':<8} {'k_fin':<7} {'Recall@5':<10} {'MRR':<8} {'Latency':<9} {'JudgeAvg':<10} {'Acc':<5} {'Compl':<6} {'Clar':<5} {'Conc':<5} {'Rel':<5} {'Style':<5}")
    print("-" * 90)

    all_results = []

    for i, (ki, kf) in enumerate(combos, 1):
        print(f"  [{i:2d}/{len(combos)}] k_init={ki:2d}, k_fin={kf:2d} ...", end=" ", flush=True)
        result = evaluate_config(ki, kf, config, test_subset, run_judge=True)
        all_results.append(result)

        judge_str = ""
        if "judge_avg" in result:
            judge_str = (
                f"{result['judge_avg']:<10.2f} "
                f"{result.get('judge_accuracy', 0):<5.1f} "
                f"{result.get('judge_completeness', 0):<6.1f} "
                f"{result.get('judge_clarity', 0):<5.1f} "
                f"{result.get('judge_conciseness', 0):<5.1f} "
                f"{result.get('judge_relevance', 0):<5.1f} "
                f"{result.get('judge_style_instruction', 0):<5.1f}"
            )
        print(
            f"{result['recall_at_5']:<10.3f} "
            f"{result['mrr']:<8.3f} "
            f"{result['avg_latency_s']:<9.2f} "
            f"{judge_str}"
        )

    # Rank by composite score: 0.4*Recall@5 + 0.3*MRR + 0.3*JudgeAvg(normalized)
    for r in all_results:
        judge_norm = r.get("judge_avg", 0) / 5.0  # normalize to 0-1
        r["composite"] = 0.4 * r["recall_at_5"] + 0.3 * r["mrr"] + 0.3 * judge_norm

    ranked = sorted(all_results, key=lambda x: x["composite"], reverse=True)

    print("\n" + "=" * 90)
    print("RANKED RESULTS (by composite: 0.4*Recall@5 + 0.3*MRR + 0.3*JudgeAvg):")
    print("=" * 90)
    for i, r in enumerate(ranked[:8], 1):
        marker = " <-- BEST" if i == 1 else ""
        print(
            f"  {i}. k_init={r['k_initial']:2d}, k_fin={r['k_final']:2d} | "
            f"Recall@5={r['recall_at_5']:.3f} MRR={r['mrr']:.3f} "
            f"JudgeAvg={r.get('judge_avg', 0):.2f} "
            f"Latency={r['avg_latency_s']:.2f}s "
            f"Composite={r['composite']:.3f}{marker}"
        )

    best = ranked[0]
    print(f"\n{'='*90}")
    print("RECOMMENDED CONFIG:")
    print(f"  k_initial (rerank_candidates) = {best['k_initial']}")
    print(f"  k_final (top_k) = {best['k_final']}")
    print(f"  Recall@5 = {best['recall_at_5']:.3f}")
    print(f"  MRR = {best['mrr']:.3f}")
    print(f"  Judge Avg Quality = {best.get('judge_avg', 0):.2f}/5.0")
    print(f"  Avg Latency = {best['avg_latency_s']:.2f}s")
    print(f"{'='*90}")

    # Save
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    output = {
        "ranked": ranked,
        "recommended": {
            "k_initial": best["k_initial"],
            "k_final": best["k_final"],
        },
        "all_results": all_results,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
