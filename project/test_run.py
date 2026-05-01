"""
Quick end-to-end test for the generalized argumentation pipeline.
Run from the project directory:
  C:\Python313\python.exe test_run.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from main import run, print_result

TEST_CASES = [
    {
        "name": "Market expansion",
        "text": (
            "We need to decide whether to expand our business into Egypt or Saudi Arabia. "
            "The primary concern is long-term market stability. "
            "Egypt has lower entry costs and a large young population but suffers from "
            "political instability and currency volatility. "
            "Saudi Arabia has high entry costs and strong government support through Vision 2030, "
            "a stable currency pegged to the USD, and a rapidly growing consumer market. "
            "Our company has limited capital so upfront costs matter significantly."
        )
    },
    {
        "name": "Work policy",
        "text": (
            "Our company needs to decide between a fully remote work policy or a hybrid model. "
            "The key concern is employee productivity and satisfaction. "
            "Productivity metrics have dropped 15 percent since going remote. "
            "Collaboration scores are low in remote settings. "
            "Office space is expensive and accounts for 20 percent of operational costs. "
            "Employee surveys show 70 percent prefer flexibility over office presence. "
            "Our team is distributed across 5 cities making daily office attendance impractical."
        )
    },
    {
        "name": "Tech stack choice",
        "text": (
            "We are choosing between React and Vue.js for our new frontend project. "
            "The main concern is developer availability and long-term maintainability. "
            "React has a much larger community and more available developers in our region. "
            "Vue has a gentler learning curve and our current team finds it easier to learn. "
            "The project will run for at least 5 years. "
            "React has stronger enterprise adoption and better tooling ecosystem. "
            "Vue has fewer breaking changes between major versions historically."
        )
    },
]


def run_test(case: dict):
    print(f"\n{'#'*60}")
    print(f"TEST: {case['name']}")
    print(f"{'#'*60}")
    try:
        result = run(case["text"])
        print_result(result)
        return True
    except Exception as e:
        import traceback
        print(f"[FAILED] {e}")
        traceback.print_exc()
        return False


if __name__ == "__main__":
    passed = 0
    for case in TEST_CASES:
        if run_test(case):
            passed += 1

    print(f"\n{'='*60}")
    print(f"Results: {passed}/{len(TEST_CASES)} passed")
    print(f"{'='*60}")
