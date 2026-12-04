"""pytest-llm-confidence: fail a test when the model wasn't sure of its answer.

Reads the model's own token probabilities, so there is no judge model, no extra API
cost, and the same response always gives the same verdict.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, List, Optional

import pytest

from proprioceptive_confidence import (
    DEFAULT_THRESHOLD,
    Answer,
    ConfidenceClient,
    ConfidenceError,
    ConfidenceReport,
    analyze,
)
from proprioceptive_confidence.core import pct, quote

DEFAULT_BASELINE_TOLERANCE = 0.10
_BASELINE_KEY = pytest.StashKey["dict"]() if hasattr(pytest, "StashKey") else None
LENS_LINE = "See every word's confidence live: pip install proprioceptive-lens  (proprioceptiveai.com)"
_RECORDS_KEY = pytest.StashKey["List[Record]"]() if hasattr(pytest, "StashKey") else None


@dataclass
class Record:
    nodeid: str
    report: ConfidenceReport
    passed: bool
    index: int = 0
    model: str = ""

    @property
    def key(self) -> str:
        return f"{self.nodeid}#{self.index}"


class ShakyAnswerError(AssertionError):
    """The model wasn't sure enough of its answer."""


def _to_report(obj: Any, threshold: float) -> ConfidenceReport:
    if isinstance(obj, Answer):
        rep = obj.report
        rep.threshold = threshold
        return rep
    return analyze(obj, threshold=threshold)


def _failure_message(report: ConfidenceReport, label: Optional[str]) -> str:
    head = f"{label}: " if label else ""
    lines = [f"{head}model wasn't sure of its answer ({report.summary()})", f"answer: {report.text!r}"]
    for t in sorted(report.shaky, key=lambda t: t.prob)[:8]:
        alts = ", ".join(f"{quote(a)} {pct(p)}" for a, p in t.alternatives if a != t.text)[:120]
        lines.append(f"  {quote(t.text)} at {pct(t.prob)}" + (f"   (alternatives: {alts})" if alts else ""))
    return "\n".join(lines)


def assert_confident(response: Any, threshold: float = DEFAULT_THRESHOLD, msg: Optional[str] = None) -> ConfidenceReport:
    """Assert every word of a response was at or above `threshold` probability.

    `response` can be an Answer, a ConfidenceReport, an OpenAI-style response
    (requested with logprobs=True), an Ollama response (requested with
    "logprobs": true), or a list of (token, logprob) pairs.
    """
    report = _to_report(response, threshold)
    if not report.tokens:
        raise ShakyAnswerError(
            "no token probabilities in the response: request it with logprobs=True "
            "(OpenAI-compatible) or \"logprobs\": true (Ollama 0.12+)"
        )
    if not report.is_confident:
        raise ShakyAnswerError(_failure_message(report, msg))
    return report


class LLMConfidence:
    """The `llm_confidence` fixture: ask a model, check responses, record results."""

    def __init__(self, request: pytest.FixtureRequest) -> None:
        self._request = request
        cfg = request.config
        marker = request.node.get_closest_marker("llm_confidence")
        threshold = _opt(cfg, "threshold")
        double_check = bool(_opt(cfg, "double_check"))
        if marker is not None:
            if marker.args:
                threshold = float(marker.args[0])
            threshold = float(marker.kwargs.get("threshold", threshold))
            double_check = bool(marker.kwargs.get("double_check", double_check))
        self.threshold = float(threshold)
        self.double_check = double_check
        self.strict = bool(_opt(cfg, "strict"))
        self.client = ConfidenceClient(
            model=_opt(cfg, "model") or None,
            base_url=_opt(cfg, "base_url") or None,
            api=_opt(cfg, "api") or None,
            threshold=self.threshold,
        )

    def _record(self, report: ConfidenceReport, model: str = "") -> None:
        recs = _records(self._request.config)
        nodeid = self._request.node.nodeid
        index = sum(1 for r in recs if r.nodeid == nodeid)
        recs.append(Record(nodeid, report, report.is_confident, index, model or self.client.model))

    def ask(self, prompt: str, model: Optional[str] = None, system: Optional[str] = None, double_check: Optional[bool] = None) -> Answer:
        """Ask the configured model. Skips the test if the model server isn't reachable
        (use --llm-confidence-strict to fail instead)."""
        dc = self.double_check if double_check is None else double_check
        try:
            ans = self.client.ask(prompt, model=model, system=system, double_check=dc)
        except ConfidenceError as exc:
            if self.strict:
                pytest.fail(f"llm-confidence: {exc}")
            pytest.skip(f"llm-confidence: {exc}")
        self._record(ans.report, ans.model)
        return ans

    def check(self, response: Any) -> ConfidenceReport:
        """Build and record a report for a response you already have."""
        report = _to_report(response, self.threshold)
        if report.tokens:
            self._record(report)
        return report

    def assert_confident(self, response: Any, threshold: Optional[float] = None, msg: Optional[str] = None) -> ConfidenceReport:
        th = self.threshold if threshold is None else threshold
        report = _to_report(response, th)
        if report.tokens and not any(r.report is report for r in _records(self._request.config)):
            self._record(report)
        return assert_confident(report, threshold=th, msg=msg)


# -- plugin hooks -------------------------------------------------------------

_DEFAULTS = {
    "threshold": DEFAULT_THRESHOLD, "model": "", "api": "", "base_url": "", "strict": False, "double_check": False,
    "report": "", "baseline": "", "update_baseline": False, "baseline_tolerance": DEFAULT_BASELINE_TOLERANCE,
}


def _opt(config: pytest.Config, name: str) -> Any:
    val = config.getoption(f"llm_confidence_{name}", default=None)
    if val not in (None, ""):
        return val
    ini = config.getini(f"llm_confidence_{name}")
    if ini not in (None, "", []):
        if name in ("threshold", "baseline_tolerance"):
            return float(ini)
        if name in ("strict", "double_check", "update_baseline"):
            return str(ini).lower() in ("1", "true", "yes", "on")
        return ini
    return _DEFAULTS[name]


def _records(config: pytest.Config) -> List[Record]:
    if _RECORDS_KEY is not None:
        return config.stash.setdefault(_RECORDS_KEY, [])
    if not hasattr(config, "_llm_confidence_records"):  # pragma: no cover - old pytest
        config._llm_confidence_records = []
    return config._llm_confidence_records  # pragma: no cover


def pytest_addoption(parser: pytest.Parser) -> None:
    g = parser.getgroup("llm-confidence", "fail tests when a language model wasn't sure of its answer")
    g.addoption("--llm-confidence-threshold", dest="llm_confidence_threshold", type=float, default=None,
                help="probability below which a word counts as shaky (default 0.8)")
    g.addoption("--llm-confidence-model", dest="llm_confidence_model", default=None, help="model for llm_confidence.ask (default llama3.2)")
    g.addoption("--llm-confidence-api", dest="llm_confidence_api", choices=["ollama", "openai"], default=None,
                help="server type for llm_confidence.ask (default ollama)")
    g.addoption("--llm-confidence-base-url", dest="llm_confidence_base_url", default=None,
                help="model server address (default $OLLAMA_HOST or http://127.0.0.1:11434)")
    g.addoption("--llm-confidence-strict", dest="llm_confidence_strict", action="store_true", default=None,
                help="fail instead of skip when the model server can't be reached")
    g.addoption("--llm-confidence-double-check", dest="llm_confidence_double_check", action="store_true", default=None,
                help="re-ask shaky short answers in full")
    g.addoption("--llm-confidence-report", dest="llm_confidence_report", default=None,
                help="write a JSON report of every confidence check to this path")
    g.addoption("--llm-confidence-baseline", dest="llm_confidence_baseline", default=None,
                help="baseline file: fail a test when its confidence dropped compared with this file")
    g.addoption("--llm-confidence-update-baseline", dest="llm_confidence_update_baseline", action="store_true", default=None,
                help="write this run's confidence into the baseline file instead of comparing")
    g.addoption("--llm-confidence-baseline-tolerance", dest="llm_confidence_baseline_tolerance", type=float, default=None,
                help="how far the lowest word probability may fall below the baseline before a test fails (default 0.10)")
    for name, help_ in [
        ("threshold", "default confidence threshold"), ("model", "default model"), ("api", "ollama or openai"),
        ("base_url", "model server address"), ("strict", "fail when the server can't be reached"),
        ("double_check", "re-ask shaky short answers"), ("report", "JSON report path"),
        ("baseline", "baseline file path"), ("update_baseline", "write the baseline instead of comparing"),
        ("baseline_tolerance", "allowed drop in lowest word probability vs the baseline"),
    ]:
        parser.addini(f"llm_confidence_{name}", help_, default="")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "llm_confidence(threshold=0.8, double_check=False): confidence settings for this test's llm_confidence checks",
    )


# -- confidence baselines ------------------------------------------------------

def _baseline(config: pytest.Config) -> dict:
    """The baseline file's checks, loaded once per session ({} when there is none)."""
    if _BASELINE_KEY is not None and _BASELINE_KEY in config.stash:
        return config.stash[_BASELINE_KEY]
    data: dict = {}
    path = _opt(config, "baseline")
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh).get("checks", {})
    if _BASELINE_KEY is not None:
        config.stash[_BASELINE_KEY] = data
    return data


def _regressions(config: pytest.Config, nodeid: str) -> List[str]:
    """Messages for this test's checks whose lowest word probability fell past the tolerance."""
    if not _opt(config, "baseline") or _opt(config, "update_baseline"):
        return []
    base = _baseline(config)
    tol = float(_opt(config, "baseline_tolerance"))
    out = []
    for r in _records(config):
        b = base.get(r.key) if r.nodeid == nodeid else None
        if not b or not r.report.tokens:
            continue
        drop = float(b["min_prob"]) - r.report.min_prob
        if drop > tol + 1e-9:
            weak = r.report.weakest
            out.append(
                f"confidence dropped vs the baseline (check {r.index + 1}): lowest word {pct(b['min_prob'])} -> "
                f"{pct(r.report.min_prob)} ({drop * 100:.0f} points, tolerance {tol * 100:.0f})"
                + (f", now {quote(weak.text)}" if weak else "")
                + f"\n  baseline answer: {b.get('text', '')!r}" + (f" from {b['model']}" if b.get("model") else "")
                + f"\n  answer now:      {r.report.text!r}" + (f" from {r.model}" if r.model else "")
            )
    return out


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if call.when != "call" or not rep.passed:
        return
    problems = _regressions(item.config, item.nodeid)
    if problems:
        rep.outcome = "failed"
        rep.longrepr = "llm-confidence: " + "\n".join(problems)


def pytest_sessionfinish(session, exitstatus) -> None:
    """With --llm-confidence-update-baseline, merge this run's checks into the baseline file."""
    config = session.config
    path = _opt(config, "baseline")
    if not (path and _opt(config, "update_baseline")):
        return
    checks = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            checks = json.load(fh).get("checks", {})
    for r in _records(config):
        if r.report.tokens:
            checks[r.key] = {
                "min_prob": round(r.report.min_prob, 4),
                "mean_prob": round(r.report.mean_prob, 4),
                "text": r.report.text,
                "model": r.model,
            }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"version": 1, "checks": dict(sorted(checks.items()))}, fh, indent=2)
        fh.write("\n")


@pytest.fixture
def llm_confidence(request: pytest.FixtureRequest) -> LLMConfidence:
    """Ask a model and assert it was sure of its answer."""
    return LLMConfidence(request)


def pytest_terminal_summary(terminalreporter, exitstatus, config) -> None:
    records = _records(config)
    if not records:
        return
    tr = terminalreporter
    tr.write_sep("=", "LLM confidence")
    shaky = 0
    compare = bool(_opt(config, "baseline")) and not _opt(config, "update_baseline")
    base = _baseline(config) if compare else {}
    tol = float(_opt(config, "baseline_tolerance"))
    dropped = compared = new_checks = 0
    for r in records:
        mark = "ok   " if r.passed else "SHAKY"
        shaky += 0 if r.passed else 1
        weak = r.report.weakest
        detail = f"lowest {quote(weak.text)} at {pct(weak.prob)}" if weak else "no tokens"
        if compare and r.report.tokens:
            b = base.get(r.key)
            if b is None:
                new_checks += 1
                detail += "  (new, no baseline)"
            else:
                compared += 1
                delta = (r.report.min_prob - float(b["min_prob"])) * 100
                if -delta > tol * 100 + 1e-7:
                    dropped += 1
                    mark = "DROP "
                detail += f"  (baseline {pct(b['min_prob'])}, {delta:+.0f} points)"
        tr.write_line(f"{mark} {r.key if len([x for x in records if x.nodeid == r.nodeid]) > 1 else r.nodeid}  {detail}")
    tr.write_line(f"{len(records)} check(s), {shaky} shaky, threshold set per test (default {pct(_opt(config, 'threshold'))})")
    if compare:
        tr.write_line(f"baseline: {compared} compared, {dropped} dropped more than {tol * 100:.0f} points, {new_checks} new")
    elif _opt(config, "baseline") and _opt(config, "update_baseline"):
        tr.write_line(f"baseline: saved {sum(1 for r in records if r.report.tokens)} check(s) to {_opt(config, 'baseline')}")
    tr.write_line(LENS_LINE)
    path = _opt(config, "report")
    if path:
        out = [{"test": r.nodeid, "passed": r.passed, **r.report.to_dict()} for r in records]
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"checks": out}, fh, indent=2)
        tr.write_line(f"wrote {path}")
