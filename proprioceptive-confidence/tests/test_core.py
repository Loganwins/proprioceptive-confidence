import math

import pytest

from proprioceptive_confidence import (
    ConfidenceClient,
    ConfidenceError,
    analyze,
    answers_agree,
    from_logprobs,
    from_ollama,
    from_openai,
)
from proprioceptive_confidence.cli import main as cli_main
from proprioceptive_confidence.testing import FakeModelServer

LN = math.log


def test_from_logprobs_flags_shaky_word():
    r = from_logprobs([("190", LN(0.66)), ("4", LN(0.97))], threshold=0.8)
    assert not r.is_confident
    assert [t.text for t in r.shaky] == ["190"]
    assert round(r.min_prob, 2) == 0.66
    assert '"190" at 66%' in r.summary()


def test_punctuation_and_whitespace_ignored_by_default():
    r = from_logprobs([("Paris", LN(0.99)), (".", LN(0.2)), (" ", LN(0.1))], threshold=0.8)
    assert r.is_confident
    r2 = from_logprobs([("Paris", LN(0.99)), (".", LN(0.2))], threshold=0.8)
    r2.content_only = False
    assert not r2.is_confident


def test_openai_shape_dict_and_legacy():
    resp = {"choices": [{"message": {"content": "Paris"}, "logprobs": {"content": [
        {"token": "Paris", "logprob": LN(0.95), "top_logprobs": [{"token": "Paris", "logprob": LN(0.95)}, {"token": "Lyon", "logprob": LN(0.03)}]}
    ]}}]}
    r = from_openai(resp)
    assert r.text == "Paris" and r.is_confident
    assert r.tokens[0].alternatives[1][0] == "Lyon"
    legacy = {"choices": [{"text": "1879", "logprobs": {"tokens": ["18", "79"], "token_logprobs": [LN(0.9), LN(0.5)]}}]}
    assert not from_openai(legacy).is_confident


def test_ollama_shape_and_analyze_autodetect():
    resp = {"message": {"content": "1904"}, "logprobs": [{"token": "190", "logprob": LN(0.66)}, {"token": "4", "logprob": LN(0.9)}]}
    assert not from_ollama(resp).is_confident
    assert not analyze(resp).is_confident
    assert analyze({"choices": []}).tokens == []
    assert analyze([("a", 0.0)]).is_confident  # logprob 0 = probability 1


def test_pydantic_like_objects_are_accepted():
    class Obj:
        def model_dump(self):
            return {"choices": [{"logprobs": {"content": [{"token": "x", "logprob": LN(0.5)}]}}]}
    assert not analyze(Obj()).is_confident


def test_answers_agree():
    assert answers_agree("1879", "Albert Einstein was born in 1879.")
    assert not answers_agree("1904", "Albert Einstein was born in 1879.")
    assert answers_agree("Canberra", "The capital of Australia is Canberra.")
    assert not answers_agree("", "anything")


@pytest.mark.parametrize("api", ["ollama", "openai"])
def test_client_end_to_end_with_double_check(api):
    answers = {
        "complete sentence": [("Albert", 0.99), (" Einstein", 0.99), (" was", 0.99), (" born", 0.99), (" in", 0.99), (" 1879", 0.95), (".", 0.99)],
        "einstein": [("190", 0.66), ("4", 0.97)],
    }
    with FakeModelServer(answers=answers) as srv:
        c = ConfidenceClient(api=api, base_url=srv.url, model="llama3.2", threshold=0.8)
        ans = c.ask("In what year was Albert Einstein born?", double_check=True)
        assert ans.text == "1904"
        assert not ans.is_confident
        assert ans.double_check is not None and ans.double_check.agrees is False
        assert "1879" in ans.double_check.second_answer
        sent = srv.requests[0]["body"]
        assert sent["logprobs"] is True and sent["top_logprobs"] == 3
        assert "llama3.2" in c.list_models()


def test_confident_answer_skips_double_check():
    with FakeModelServer(answers={"capital": [("Paris", 0.98)]}) as srv:
        ans = ConfidenceClient(base_url=srv.url).ask("Capital of France?", double_check=True)
        assert ans.is_confident and ans.double_check is None
        assert len(srv.requests) == 1


def test_server_without_logprobs_raises_clear_error():
    with FakeModelServer(logprobs=False) as srv:
        with pytest.raises(ConfidenceError, match="no token probabilities"):
            ConfidenceClient(base_url=srv.url).ask("hi")


def test_unreachable_server_raises():
    with pytest.raises(ConfidenceError, match="could not reach"):
        ConfidenceClient(base_url="http://127.0.0.1:9", timeout=2).ask("hi")


def test_cli_json_and_text(capsys):
    with FakeModelServer(answers={"einstein": [("190", 0.66), ("4", 0.97)]}) as srv:
        assert cli_main(["--base-url", srv.url, "--json", "When was Einstein born?"]) == 0
        out = capsys.readouterr().out
        assert '"is_confident": false' in out
        assert cli_main(["--base-url", srv.url, "When was Einstein born?"]) == 0
        out = capsys.readouterr().out
        assert "shaky" in out and "pip install proprioceptive-lens" in out
    assert cli_main(["--base-url", "http://127.0.0.1:9", "hi"]) == 2
