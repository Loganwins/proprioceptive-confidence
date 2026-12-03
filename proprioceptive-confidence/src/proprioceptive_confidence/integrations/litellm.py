"""LiteLLM logger: a confidence report for every completion that returns logprobs.

    import litellm
    from proprioceptive_confidence.integrations.litellm import ConfidenceLogger

    conf = ConfidenceLogger(threshold=0.8)
    litellm.callbacks = [conf]
    litellm.completion(model="ollama_chat/llama3.2", messages=[...], logprobs=True)
    print(conf.last_report.summary())

Requires litellm: pip install "proprioceptive-confidence[litellm]"
"""

from __future__ import annotations

from typing import Any, Callable, Optional

try:
    from litellm.integrations.custom_logger import CustomLogger
except ImportError as exc:  # pragma: no cover
    raise ImportError('install LiteLLM support with: pip install "proprioceptive-confidence[litellm]"') from exc

from ..core import DEFAULT_THRESHOLD, ConfidenceReport, _as_dict
from ._common import LowConfidenceError, _Collector, report_from_logprobs_field

__all__ = ["ConfidenceLogger", "LowConfidenceError"]


class ConfidenceLogger(CustomLogger, _Collector):
    """Collects a ConfidenceReport from each successful completion."""

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        on_report: Optional[Callable[[ConfidenceReport], None]] = None,
        raise_on_low: bool = False,
    ) -> None:
        CustomLogger.__init__(self)
        _Collector.__init__(self, threshold=threshold, on_report=on_report, raise_on_low=raise_on_low)

    def _handle(self, response_obj: Any) -> None:
        data = _as_dict(response_obj) or {}
        choices = data.get("choices") if isinstance(data, dict) else None
        if not choices:
            return
        first = _as_dict(choices[0]) or {}
        logprobs = first.get("logprobs") if isinstance(first, dict) else None
        if logprobs is None:
            return
        self._record(report_from_logprobs_field(logprobs, self.threshold))

    def log_success_event(self, kwargs, response_obj, start_time, end_time):  # noqa: D401
        self._handle(response_obj)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._handle(response_obj)
