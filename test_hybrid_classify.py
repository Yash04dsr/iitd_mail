"""
Test the HYBRID classifier (qwen3:1.7b -> qwen3:8b escalation).
Uses the production classify_intent function to validate real behavior.
"""
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from classify import classify_intent


TEST_EMAILS = [
    {
        "id": "on_season_minix",
        "expected": "hiring",
        "sender": "Kinshu <kinshu@minix.one>",
        "subject": "Intent to Recruit for Placement Season 2026-27",
        "body": "We want to participate in campus placement for Quantitative Developer roles. Please share registration process and timeline.",
    },
    {
        "id": "on_season_accustomed",
        "expected": "hiring",
        "sender": "hr@accustomedservices.com",
        "subject": "Proposal for Campus Hiring Collaboration",
        "body": "We are Accustomed Services, a staffing company. We would like to propose a campus hiring collaboration with IIT Delhi for the upcoming placement season 2026-27 for various roles.",
    },
    {
        "id": "on_season_google",
        "expected": "hiring",
        "sender": "recruiter@google.com",
        "subject": "Campus Placement 2026-27 - Software Engineer Roles",
        "body": "Google would like to participate in the upcoming placement season 2026-27 for SDE and ML Engineer roles. Please share the registration process.",
    },
    {
        "id": "off_batch_loom",
        "expected": "hiring",
        "sender": "karishma@loomsolar.com",
        "subject": "Hiring 2024 & 2025 IIT Delhi Alumni",
        "body": "We at Loom Solar are looking to hire from graduating batches 2024 and 2025 (alumni) for full-time engineering roles. Immediate joining preferred. Please share this with your alumni network.",
    },
    {
        "id": "notice_hackathon",
        "expected": "iitd_notices",
        "sender": "Sapana <sapana.sengar@timesinternet.in>",
        "subject": "National-Level Hackathon - Share with IIT Delhi Students",
        "body": "We are organizing a national-level hackathon with prize pool of 10 lakhs. Kindly share this opportunity with your students. Registration open at bit.ly/hackathon.",
    },
    {
        "id": "notice_workshop",
        "expected": "iitd_notices",
        "sender": "outreach@edtech.com",
        "subject": "Free Workshop on AI/ML for Students",
        "body": "We would like to conduct a free workshop on AI/ML for IIT Delhi students. Please help circulate to interested students.",
    },
    {
        "id": "query_dept",
        "expected": "query",
        "sender": "hr@techco.com",
        "subject": "Question about departments",
        "body": "Thanks for the info. Could you tell us which departments at IIT Delhi are strongest in coding and software? We want to target our recruitment.",
    },
    {
        "id": "query_timeline",
        "expected": "query",
        "sender": "recruiter@bigco.com",
        "subject": "Timeline query for placements",
        "body": "Hi, we've registered. Can you share the tentative interview schedule and pre-process dates for placement season 2026-27?",
    },
    {
        "id": "non_rel_saas_pitch",
        "expected": "non_relevant",
        "sender": "promo@saasplatform.com",
        "subject": "Boost your HR productivity with our platform!",
        "body": "Are you looking to streamline HR? Our AI-powered platform helps recruiters save 40% time. Book a demo at saasplatform.com/demo.",
    },
    {
        "id": "non_rel_newsletter",
        "expected": "non_relevant",
        "sender": "newsletter@industry.com",
        "subject": "Weekly Industry Newsletter",
        "body": "This week's roundup: AI investments hit record highs, new frameworks, top hiring trends. Read at industry.com/weekly.",
    },
]


def main():
    print(f"Testing HYBRID classifier (qwen3:1.7b -> qwen3:8b escalation)")
    print(f"Test set: {len(TEST_EMAILS)} representative emails")
    print("=" * 78)

    # Warm both models
    import requests
    for model in ["qwen3:1.7b", "qwen3:8b"]:
        try:
            requests.post("http://localhost:11434/api/generate",
                          json={"model": model, "prompt": "hi", "stream": False,
                                "options": {"num_predict": 3}}, timeout=60)
        except Exception:
            pass

    correct = 0
    total_time = 0.0
    failures = []

    for test in TEST_EMAILS:
        t0 = time.time()
        category, confidence, reason = classify_intent(
            sender=test["sender"],
            subject=test["subject"],
            body=test["body"],
        )
        elapsed = time.time() - t0
        total_time += elapsed
        is_correct = category == test["expected"]
        if is_correct:
            correct += 1
        else:
            failures.append((test["id"], test["expected"], category, reason[:60]))

        mark = "PASS" if is_correct else "FAIL"
        print(f"  [{mark}] {test['id']:25s} | exp={test['expected']:14s} pred={category:14s} | conf={confidence:.2f} | {elapsed:5.1f}s")

    accuracy = correct / len(TEST_EMAILS) * 100
    avg_time = total_time / len(TEST_EMAILS)

    print("=" * 78)
    print(f"HYBRID ACCURACY: {correct}/{len(TEST_EMAILS)} = {accuracy:.1f}%")
    print(f"Total: {total_time:.1f}s | Avg per email: {avg_time:.1f}s")
    print()
    print(f"Comparison to prior runs:")
    print(f"  qwen3:8b only:   ~100% accuracy, ~55s/email")
    print(f"  qwen3:1.7b only:  90% accuracy, ~11s/email")
    print(f"  HYBRID:          {accuracy:.0f}% accuracy, {avg_time:.1f}s/email")

    if failures:
        print(f"\nFAILURES ({len(failures)}):")
        for fid, exp, pred, reason in failures:
            print(f"  {fid}: expected={exp}, got={pred}")
            print(f"    reason: {reason}")


if __name__ == "__main__":
    main()
