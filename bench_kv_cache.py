"""
Benchmark the effect of KV cache reuse (prompt prefix caching) on classification.

Test scenarios:
  A. Cold start (model unloaded) -> classify email 1
  B. Warm model, cold prefix -> classify email 2 (different from 1)
  C. Warm model, warm prefix -> classify email 3 (same prompt structure as 2)
  D. Warm model, warm prefix, IDENTICAL body -> classify email 3 again (should be fastest)

Also compares hybrid classifier with/without explicit warmup().
"""
import time
import sys
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from classify import classify_intent
from llm import warmup_models, _load_ollama_config


HOST = _load_ollama_config().get("host", "http://localhost:11434")


def unload_models():
    """Force-unload models by setting keep_alive=0."""
    cfg = _load_ollama_config()
    for key in ("fast_model", "model"):
        name = cfg.get(key, "")
        if not name:
            continue
        try:
            requests.post(f"{HOST}/api/generate",
                          json={"model": name, "prompt": "", "keep_alive": 0},
                          timeout=30)
        except Exception:
            pass


EMAIL_1 = {
    "sender": "recruiter@google.com",
    "subject": "Campus Placement 2026-27 - SDE Roles",
    "body": "Google would like to participate in the upcoming placement season 2026-27 for SDE roles. Please share the registration process.",
}
EMAIL_2 = {
    "sender": "hr@microsoft.com",
    "subject": "Internship Season 2026-27",
    "body": "Microsoft is interested in the 2026 intern batch. Please share the process to register on the portal.",
}
EMAIL_3 = {
    "sender": "hr@amazon.com",
    "subject": "Placement Interest 2026-27",
    "body": "Amazon wants to participate in the 2026-27 placement season for SDE and applied scientist roles.",
}


def timed_classify(email: dict, label: str) -> float:
    t0 = time.time()
    cat, conf, _ = classify_intent(**email)
    dt = time.time() - t0
    print(f"  {label:40s} | {dt:6.2f}s | cat={cat:8s} conf={conf:.2f}")
    return dt


def main():
    print("=" * 78)
    print("KV CACHE BENCHMARK")
    print("=" * 78)

    # ── SCENARIO 1: No warmup, cold everything ─────────────────────────
    print("\n[1] COLD (no warmup, models unloaded)")
    unload_models()
    time.sleep(2)
    t_cold_1 = timed_classify(EMAIL_1, "cold start, email 1")
    t_cold_2 = timed_classify(EMAIL_2, "warm model, new email 2")
    t_cold_3 = timed_classify(EMAIL_3, "warm model + prefix, email 3")

    # ── SCENARIO 2: Explicit warmup ─────────────────────────────────────
    print("\n[2] WITH warmup() called first")
    unload_models()
    time.sleep(2)
    t_warmup = time.time()
    warmup_models(prime_prefixes=True, verbose=False)
    t_warmup = time.time() - t_warmup
    print(f"  {'warmup() cost':40s} | {t_warmup:6.2f}s")

    t_warm_1 = timed_classify(EMAIL_1, "post-warmup, email 1")
    t_warm_2 = timed_classify(EMAIL_2, "post-warmup, email 2")
    t_warm_3 = timed_classify(EMAIL_3, "post-warmup, email 3")

    # ── SUMMARY ─────────────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"  Cold start (no warmup):")
    print(f"    email 1 (fully cold):    {t_cold_1:6.2f}s")
    print(f"    email 2 (warm model):    {t_cold_2:6.2f}s")
    print(f"    email 3 (warm+prefix):   {t_cold_3:6.2f}s")
    print(f"  With explicit warmup:")
    print(f"    warmup() cost:           {t_warmup:6.2f}s (one-time, amortized)")
    print(f"    email 1:                 {t_warm_1:6.2f}s")
    print(f"    email 2:                 {t_warm_2:6.2f}s")
    print(f"    email 3:                 {t_warm_3:6.2f}s")
    print()
    saved_per_email = t_cold_1 - t_warm_1
    print(f"  First-email speedup w/ warmup: {saved_per_email:+.2f}s")
    print(f"  (warmup pays off if batch >= {max(1, int(t_warmup/max(0.1, saved_per_email))+1)} emails)")


if __name__ == "__main__":
    main()
