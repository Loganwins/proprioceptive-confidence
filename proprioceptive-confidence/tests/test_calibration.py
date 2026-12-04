import json

import pytest

from proprioceptive_confidence import ConfidenceClient
from proprioceptive_confidence.calibration import (
    ItemResult,
    calibrate,
    evaluate,
    is_correct,
    load_items,
    sample_items,
)
from proprioceptive_confidence.cli import main
from proprioceptive_confidence.testing import FakeModelServer


def test_is_correct_matches_whole_words_ignoring_case_accents_and_punctuation():
    assert is_correct("Paris.", ["Paris"])
    assert is_correct("Albert Einstein was born in 1879.", ["1879"])
    assert is_correct("Gabriel García Márquez", ["Garcia Marquez"])
    assert is_correct("2^10 = 1,024", ["1024"])
    assert is_correct("<think>maybe 1904</think>1879", ["1879"])
    assert not is_correct("<think>1879?</think>1904", ["1879"])
    assert not is_correct("16", ["6"])
    assert not is_correct("Johnson", ["Andrew Johnson"])
    assert is_correct("Bern", ["Bern", "Berne"])
    assert not is_correct("", ["Paris"])


def _r(correct, p):
    return ItemResult("q", ["a"], "a" if correct else "b", correct, p, p)


def test_evaluate_builds_the_threshold_table_and_recommends_the_best_balance():
    items = [_r(True, p) for p in (0.99, 0.98, 0.97, 0.95, 0.9, 0.72)] + [_r(False, p) for p in (0.4, 0.55, 0.65, 0.93)]
    res = evaluate("m", items)
    assert (res.n_right, res.n_wrong) == (6, 4)
    assert res.accuracy == pytest.approx(0.6)
    # right answers beat wrong ones in 22 of 24 pairs (0.93 beats 0.9 and 0.72)
    assert res.auroc == pytest.approx(22 / 24)
    row = {r.threshold: r for r in res.rows}
    assert (row[0.7].wrong_caught, row[0.7].right_flagged, row[0.7].kept) == (3, 0, 7)
    assert row[0.7].kept_accuracy == pytest.approx(6 / 7)
    # 0.7 catches 3/4 wrong with 0/6 right flagged: Youden 0.75, the best; ties go to the lower threshold
    assert res.recommended.threshold == 0.7
    assert "catches 3 of 4 wrong answers" in res.recommended_reason
    assert 0 <= res.ece <= 1
    text = res.summary_text()
    assert "6 of 10 right" in text and "<- recommended" in text and "AUROC 0.92" in text


def test_target_accuracy_picks_the_lowest_threshold_that_reaches_it():
    items = [_r(True, p) for p in (0.99, 0.98, 0.97, 0.95, 0.9, 0.72)] + [_r(False, p) for p in (0.4, 0.55, 0.65, 0.93)]
    res = evaluate("m", items, target_accuracy=0.85)
    assert res.recommended.threshold == 0.7 and res.recommended.kept_accuracy >= 0.85
    res = evaluate("m", items, target_accuracy=0.99)
    assert res.recommended.threshold == 0.95 and res.recommended.kept_accuracy == 1.0
    sure_but_wrong = items + [_r(False, 0.995)]
    res = evaluate("m", sure_but_wrong, target_accuracy=0.99)
    assert "No threshold kept" in res.recommended_reason and res.recommended is not None


def test_evaluate_handles_all_right_all_wrong_and_errors():
    res = evaluate("m", [_r(True, 0.9), _r(True, 0.5)])
    assert res.recommended is None and "Every answer was right" in res.recommended_reason and res.auroc is None
    res = evaluate("m", [_r(False, 0.9)])
    assert res.recommended is None and "Every answer was wrong" in res.recommended_reason
    err = ItemResult("q", ["a"], "", False, 0.0, 0.0, error="timeout")
    res = evaluate("m", [_r(True, 0.9), _r(False, 0.3), err])
    assert len(res.scored) == 2 and res.to_dict()["errors"] == 1
    assert evaluate("m", []).summary_text().startswith("No answers")


def test_load_items_from_jsonl_json_and_csv(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"question": "Capital of France?", "answer": "Paris"}\n\n{"prompt": "Swiss capital?", "answers": ["Bern", "Berne"], "id": 7}\n')
    items = load_items(str(p))
    assert [i.answers for i in items] == [["Paris"], ["Bern", "Berne"]] and items[1].id == "7"
    p = tmp_path / "q.json"
    p.write_text(json.dumps([{"input": "2+2?", "target": 4}]))
    assert load_items(str(p))[0].answers == ["4"]
    p = tmp_path / "q.csv"
    p.write_text("question,answer\nSwiss capital?,Bern|Berne\n")
    assert load_items(str(p))[0].answers == ["Bern", "Berne"]
    p = tmp_path / "bad.jsonl"
    p.write_text('{"question": "no answer"}\n')
    with pytest.raises(ValueError, match="item 1"):
        load_items(str(p))


def test_sample_items_are_well_formed_and_their_answers_match_themselves():
    items = sample_items()
    assert len(items) == 60 and len({i.question for i in items}) == 60
    for it in items:
        assert it.answers and all(is_correct(a, it.answers) for a in it.answers)


def test_calibrate_end_to_end_against_a_fake_model():
    answers = {
        "Einstein": [("190", 0.5), ("4", 0.9)],     # wrong and unsure
        "Darwin": [("1809", 0.97)],                  # right and sure
        "Curie": [("1867", 0.62)],                   # right but unsure
        "Shakespeare": [("1564", 0.99)],             # right and sure
        "Mozart": [("1791", 0.96)],                  # wrong but sure (a confident mistake)
    }
    items = [i for i in sample_items() if any(k in i.question for k in answers)]
    seen = []
    with FakeModelServer(answers=answers) as srv:
        res = calibrate(items, ConfidenceClient(base_url=srv.url), progress=lambda i, n, r: seen.append((i, n)))
        sys_msgs = [r["body"]["messages"][0] for r in srv.requests]
    assert seen[-1] == (5, 5)
    assert all(m["role"] == "system" and "short" in m["content"] for m in sys_msgs)
    by_q = {r.question.split()[-2]: r for r in res.items}
    assert by_q["Einstein"].correct is False and by_q["Einstein"].min_prob == pytest.approx(0.5)
    assert by_q["Curie"].correct is True and by_q["Mozart"].correct is False
    assert (res.n_right, res.n_wrong) == (3, 2)
    assert res.recommended is not None


def test_cli_calibrate_writes_json(tmp_path, capsys):
    qf = tmp_path / "q.jsonl"
    qf.write_text('{"question": "Capital of France?", "answer": "Paris"}\n{"question": "Year Einstein born?", "answer": "1879"}\n')
    out = tmp_path / "out.json"
    with FakeModelServer(answers={"France": [("Paris", 0.99)], "Einstein": [("1904", 0.45)]}) as srv:
        code = main(["calibrate", str(qf), "--base-url", srv.url, "--quiet", "--json", str(out)])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["right"] == 1 and data["wrong"] == 1 and data["recommended_threshold"] is not None
    printed = capsys.readouterr().out
    assert "1 of 2 right" in printed and "Recommended threshold" in printed


def test_cli_calibrate_reports_an_unreachable_server(capsys):
    code = main(["calibrate", "--sample", "--base-url", "http://127.0.0.1:9", "--quiet", "--limit", "2"])
    assert code == 2 and "proprioconf calibrate:" in capsys.readouterr().err


def test_cli_still_answers_plain_questions():
    with FakeModelServer(answers={"France": [("Paris", 0.99)]}) as srv:
        assert main(["Capital of France?", "--base-url", srv.url]) == 0
