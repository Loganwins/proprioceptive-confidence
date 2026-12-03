from __future__ import annotations

from typing import Any, Callable, List, Optional

from ..core import DEFAULT_THRESHOLD, ConfidenceReport, Token, _as_dict, _token_from_entry


class LowConfidenceError(RuntimeError):
    """Raised by an adapter in raise_on_low mode when an answer has shaky words."""

    def __init__(self, report: ConfidenceReport) -> None:
        super().__init__(report.summary())
        self.report = report


def report_from_logprobs_field(value: Any, threshold: float) -> ConfidenceReport:
    """Accept {"content": [...]} (OpenAI), a list of entries (Ollama) or None."""
    value = _as_dict(value)
    entries: List[Any] = []
    if isinstance(value, dict):
        entries = value.get("content") or []
        if not entries and value.get("tokens") and value.get("token_logprobs"):
            entries = [{"token": t, "logprob": lp} for t, lp in zip(value["tokens"], value["token_logprobs"])]
    elif isinstance(value, list):
        entries = value
    return ConfidenceReport(tokens=[_token_from_entry(e) for e in entries], threshold=threshold)


class _Collector:
    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        on_report: Optional[Callable[[ConfidenceReport], None]] = None,
        raise_on_low: bool = False,
    ) -> None:
        self.threshold = threshold
        self.on_report = on_report
        self.raise_on_low = raise_on_low
        self.reports: List[ConfidenceReport] = []

    @property
    def last_report(self) -> Optional[ConfidenceReport]:
        return self.reports[-1] if self.reports else None

    def _record(self, report: ConfidenceReport) -> None:
        if not report.tokens:
            return
        self.reports.append(report)
        if self.on_report is not None:
            self.on_report(report)
        if self.raise_on_low and not report.is_confident:
            raise LowConfidenceError(report)


__all__ = ["LowConfidenceError", "report_from_logprobs_field", "_Collector", "Token"]
