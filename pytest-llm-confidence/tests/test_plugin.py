import json

import pytest

from proprioceptive_confidence.testing import FakeModelServer

pytest_plugins = "pytester"

ANSWERS = {
    "complete sentence": [("The", 0.99), (" capital", 0.99), (" is", 0.99), (" Canberra", 0.97), (".", 0.99)],
    "australia": [("Syd", 0.41), ("ney", 0.99)],
    "france": [("Paris", 0.98)],
}


@pytest.fixture
def server():
    with FakeModelServer(answers=ANSWERS) as srv:
        yield srv


def test_confident_answer_passes(pytester, server):
    pytester.makepyfile(
        """
        def test_it(llm_confidence):
            ans = llm_confidence.ask("Capital of France?")
            assert ans.text == "Paris"
            llm_confidence.assert_confident(ans)
        """
    )
    res = pytester.runpytest("--llm-confidence-base-url", server.url, "-p", "no:cacheprovider")
    res.assert_outcomes(passed=1)
    res.stdout.fnmatch_lines(["*LLM confidence*", "ok   *test_it*lowest \"Paris\" at 98%*", "*pip install proprioceptive-lens*"])


def test_shaky_answer_fails_with_readable_message(pytester, server):
    pytester.makepyfile(
        """
        def test_it(llm_confidence):
            ans = llm_confidence.ask("Capital of Australia?")
            llm_confidence.assert_confident(ans)
        """
    )
    res = pytester.runpytest("--llm-confidence-base-url", server.url)
    res.assert_outcomes(failed=1)
    res.stdout.fnmatch_lines(["*ShakyAnswerError*", "*\"Syd\" at 41%*", "SHAKY *test_it*"])


def test_marker_threshold_and_double_check(pytester, server):
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.llm_confidence(threshold=0.3, double_check=True)
        def test_low_bar(llm_confidence):
            ans = llm_confidence.ask("Capital of Australia?")
            llm_confidence.assert_confident(ans)
            assert ans.double_check is None  # confident at 0.3, so no re-ask

        @pytest.mark.llm_confidence(0.99, double_check=True)
        def test_high_bar(llm_confidence):
            ans = llm_confidence.ask("Capital of Australia?")
            assert ans.double_check is not None
            assert ans.double_check.agrees is False   # 'Sydney' vs 'The capital is Canberra.'
        """
    )
    res = pytester.runpytest("--llm-confidence-base-url", server.url)
    res.assert_outcomes(passed=2)


def test_skips_when_server_unreachable_and_strict_fails(pytester):
    pytester.makepyfile(
        """
        def test_it(llm_confidence):
            llm_confidence.ask("hello")
        """
    )
    res = pytester.runpytest("--llm-confidence-base-url", "http://127.0.0.1:9")
    res.assert_outcomes(skipped=1)
    res = pytester.runpytest("--llm-confidence-base-url", "http://127.0.0.1:9", "--llm-confidence-strict")
    res.assert_outcomes(failed=1)


def test_plain_assert_helper_and_json_report(pytester, tmp_path):
    report_path = tmp_path / "conf.json"
    pytester.makepyfile(
        """
        import math
        import pytest
        from pytest_llm_confidence import assert_confident, ShakyAnswerError

        RESP = {"choices": [{"message": {"content": "1904"}, "logprobs": {"content": [
            {"token": "190", "logprob": math.log(0.66)}, {"token": "4", "logprob": math.log(0.97)}]}}]}

        def test_helper_raises():
            with pytest.raises(ShakyAnswerError, match='"190" at 66%'):
                assert_confident(RESP)

        def test_helper_passes_with_lower_threshold():
            assert_confident(RESP, threshold=0.5)

        def test_no_logprobs_is_explained():
            with pytest.raises(ShakyAnswerError, match="no token probabilities"):
                assert_confident({"choices": [{"message": {"content": "x"}}]})

        def test_check_records(llm_confidence):
            rep = llm_confidence.check(RESP)
            assert not rep.is_confident
        """
    )
    res = pytester.runpytest("--llm-confidence-report", str(report_path))
    res.assert_outcomes(passed=4)
    data = json.loads(report_path.read_text())
    assert data["checks"][0]["is_confident"] is False
    assert data["checks"][0]["shaky"][0]["text"] == "190"


def test_ini_settings(pytester, server):
    pytester.makeini(
        f"""
        [pytest]
        llm_confidence_base_url = {server.url}
        llm_confidence_threshold = 0.3
        """
    )
    pytester.makepyfile(
        """
        def test_it(llm_confidence):
            assert llm_confidence.threshold == 0.3
            llm_confidence.assert_confident(llm_confidence.ask("Capital of Australia?"))
        """
    )
    pytester.runpytest().assert_outcomes(passed=1)


def test_no_summary_when_plugin_unused(pytester):
    pytester.makepyfile("def test_x():\n    assert True\n")
    res = pytester.runpytest()
    res.assert_outcomes(passed=1)
    assert "LLM confidence" not in res.stdout.str()
