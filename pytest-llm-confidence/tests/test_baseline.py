import json

import pytest

from proprioceptive_confidence.testing import FakeModelServer

pytest_plugins = "pytester"

TESTS = """
def test_capital(llm_confidence):
    ans = llm_confidence.ask("Capital of France? One word.")
    assert "Paris" in ans.text

def test_two_checks(llm_confidence):
    llm_confidence.ask("Capital of France? One word.")
    llm_confidence.ask("Year Einstein was born?")
"""

BEFORE = {"france": [("Paris", 0.98)], "einstein": [("1879", 0.95)]}
AFTER_DROP = {"france": [("Paris", 0.61)], "einstein": [("1879", 0.93)]}   # still right, much less sure


def _run(pytester, answers, *args):
    with FakeModelServer(answers=answers) as srv:
        return pytester.runpytest("--llm-confidence-base-url", srv.url, "-p", "no:cacheprovider", *args)


def test_update_then_compare_catches_a_confidence_drop(pytester):
    pytester.makepyfile(TESTS)
    res = _run(pytester, BEFORE, "--llm-confidence-baseline", "conf.json", "--llm-confidence-update-baseline")
    res.assert_outcomes(passed=2)
    res.stdout.fnmatch_lines(["*baseline: saved 3 check(s) to conf.json*"])
    data = json.loads((pytester.path / "conf.json").read_text())
    keys = sorted(data["checks"])
    assert keys == [
        "test_update_then_compare_catches_a_confidence_drop.py::test_capital#0",
        "test_update_then_compare_catches_a_confidence_drop.py::test_two_checks#0",
        "test_update_then_compare_catches_a_confidence_drop.py::test_two_checks#1",
    ]
    assert data["checks"][keys[0]]["min_prob"] == pytest.approx(0.98) and data["checks"][keys[0]]["model"] == "llama3.2"

    # same answers, much less sure: both tests that ask about France now fail, the Einstein check (-2 points) is fine
    res = _run(pytester, AFTER_DROP, "--llm-confidence-baseline", "conf.json")
    res.assert_outcomes(failed=2)
    res.stdout.fnmatch_lines([
        "*confidence dropped vs the baseline (check 1): lowest word 98% -> 61% (37 points, tolerance 10)*",
        "*baseline answer: 'Paris' from llama3.2*",
        "DROP *test_capital*(baseline 98%, -37 points)*",
        "ok   *test_two_checks#1*(baseline 95%, -2 points)*",
        "*baseline: 3 compared, 2 dropped more than 10 points, 0 new*",
    ])

    # a looser tolerance lets the same run pass
    res = _run(pytester, AFTER_DROP, "--llm-confidence-baseline", "conf.json", "--llm-confidence-baseline-tolerance", "0.5")
    res.assert_outcomes(passed=2)


def test_new_checks_and_ini_settings(pytester):
    pytester.makepyfile(TESTS)
    pytester.makeini("[pytest]\nllm_confidence_baseline = base.json\nllm_confidence_baseline_tolerance = 0.2\n")
    (pytester.path / "base.json").write_text(json.dumps({"version": 1, "checks": {
        "test_new_checks_and_ini_settings.py::test_capital#0": {"min_prob": 0.75, "text": "Paris", "model": "old"},
    }}))
    res = _run(pytester, AFTER_DROP)   # 0.75 -> 0.61 is 14 points, inside the 20-point tolerance
    res.assert_outcomes(passed=2)
    res.stdout.fnmatch_lines(["*baseline: 1 compared, 0 dropped more than 20 points, 2 new*"])


def test_update_merges_and_keeps_checks_that_did_not_run(pytester):
    pytester.makepyfile(TESTS)
    (pytester.path / "b.json").write_text(json.dumps({"version": 1, "checks": {"other.py::test_x#0": {"min_prob": 0.9}}}))
    _run(pytester, BEFORE, "--llm-confidence-baseline", "b.json", "--llm-confidence-update-baseline", "-k", "capital")
    checks = json.loads((pytester.path / "b.json").read_text())["checks"]
    assert "other.py::test_x#0" in checks and len(checks) == 2


def test_failing_tests_are_not_double_reported_and_no_baseline_means_no_change(pytester):
    pytester.makepyfile(
        """
        def test_wrong(llm_confidence):
            ans = llm_confidence.ask("Capital of France? One word.")
            assert ans.text == "Lyon"
        """
    )
    (pytester.path / "conf.json").write_text(json.dumps({"version": 1, "checks": {
        "test_failing_tests_are_not_double_reported_and_no_baseline_means_no_change.py::test_wrong#0": {"min_prob": 0.99},
    }}))
    res = _run(pytester, AFTER_DROP, "--llm-confidence-baseline", "conf.json")
    res.assert_outcomes(failed=1)
    assert "confidence dropped" not in res.stdout.str()
    res = _run(pytester, AFTER_DROP)
    res.assert_outcomes(failed=1)
    assert "baseline:" not in res.stdout.str()
